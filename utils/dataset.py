import os
import torch
import networkx as nx
import community as community_louvain
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Louvain helper (runs at preprocessing time, cached — NOT in forward pass)
# ---------------------------------------------------------------------------

def build_louvain_hyperedges(edge_index, num_nodes, max_community_size=64):
    """
    Louvain 社群偵測 → 社群內節點的 pairwise 邊 [2, E]。
    和 BotSTHCL 完全相同的建構方式，可直接傳給 HypergraphConv。
    """
    G = nx.Graph()
    edge_list = edge_index.t().cpu().numpy().tolist()
    if len(edge_list) == 0:
        if num_nodes > 1:
            edge_list = [
                [i, j]
                for i in range(num_nodes)
                for j in range(i + 1, min(num_nodes, i + max_community_size))
            ]
        else:
            edge_list = [[0, 0]]
    G.add_edges_from(edge_list)
    partition = community_louvain.best_partition(G)
    if not partition:
        partition = {n: 0 for n in G.nodes()}

    communities = {}
    for node, comm in partition.items():
        communities.setdefault(comm, []).append(node)

    edges = []
    for comm_nodes in communities.values():
        if len(comm_nodes) > max_community_size:
            comm_nodes = comm_nodes[:max_community_size]
        if len(comm_nodes) > 1:
            for i in range(len(comm_nodes)):
                for j in range(i + 1, len(comm_nodes)):
                    edges.append([comm_nodes[i], comm_nodes[j]])
        else:
            edges.append([comm_nodes[0], comm_nodes[0]])

    return torch.tensor(edges, dtype=torch.long).t().contiguous()


# ---------------------------------------------------------------------------

def load_graphs(dataset_name, interval):
    assert interval in ['year', 'month', 'three_months', 'six_months', '15_months',
                        '18_months', '21_months', '24_months', '9_months']
    assert dataset_name in ['Twibot-20', 'Twibot-22']
    interval_dict = {'year': 12, 'month': 1, 'three_months': 3, 'six_months': 6, '9_months': 9,
                     '18_months': 18, '15_months': 15, '21_months': 21, '24_months': 24}
    files = os.listdir(r"./data/{}/graph_data/graphs".format(dataset_name))
    files = sorted(files)
    file_name = []
    for index in range(-1, -len(files) - 1, -interval_dict[interval]):
        file_name.append(files[index])
    file_name.reverse()
    print(file_name)
    graph_list = [torch.load(r"./data/{}/graph_data/graphs/{}".format(dataset_name, file), weights_only=False) for file in file_name]
    return graph_list, file_name


def load_split_index(dataset_name):
    train_idx = torch.load(r"./data/{}/processed_data/train_idx.pt".format(dataset_name), weights_only=False)
    val_idx = torch.load(r"./data/{}/processed_data/val_idx.pt".format(dataset_name), weights_only=False)
    test_idx = torch.load(r"./data/{}/processed_data/test_idx.pt".format(dataset_name), weights_only=False)
    return train_idx, val_idx, test_idx


def load_labels(dataset_name):
    labels = torch.load(r"./data/{}/processed_data/label.pt".format(dataset_name), weights_only=False)
    return labels


def load_features(dataset_name):
    des_tensor = torch.load('./data/{}/processed_data/des_tensor.pt'.format(dataset_name), weights_only=False)
    tweets_tensor = torch.load('./data/{}/processed_data/tweets_tensor.pt'.format(dataset_name), weights_only=False)
    num_prop = torch.load('./data/{}/processed_data/num_properties_tensor.pt'.format(dataset_name), weights_only=False)
    category_prop = torch.load('./data/{}/processed_data/cat_properties_tensor.pt'.format(dataset_name), weights_only=False)
    return des_tensor, tweets_tensor, num_prop, category_prop


class Dataset:
    def __init__(self, dataset_name, interval, batch_size, seed, window_size, device):
        super().__init__()
        self.dataset_name = dataset_name
        self.interval = interval
        self.batch_size = batch_size
        self.seed = seed
        self.window_size = window_size
        self.device = device
        self.graphs, self.graphs_file_name_list = load_graphs(dataset_name, interval)

        self.train_idx, self.val_idx, self.test_idx = load_split_index(dataset_name)
        self.labels = load_labels(dataset_name)
        self.des_tensor, self.tweets_tensor, self.num_prop, self.category_prop = load_features(dataset_name)

        self.graphs = [graph.to(self.device) for graph in self.graphs]
        self.train_idx = self.train_idx.to(self.device)
        self.val_idx = self.val_idx.to(self.device)
        self.test_idx = self.test_idx.to(self.device)
        self.labels = self.labels.to(self.device)
        self.des_tensor = self.des_tensor.to(self.device)
        self.tweets_tensor = self.tweets_tensor.to(self.device)
        self.num_prop = self.num_prop.to(self.device)
        self.category_prop = self.category_prop.to(self.device)

        (self.train_right, self.train_n_id, self.train_edge_index,
         self.train_edge_type, self.train_exist_nodes,
         self.train_clustering_coefficient, self.train_bidirectional_links_ratio,
         self.train_hyper_edge_index) = self.get_final_data(type='train')

        (self.val_right, self.val_n_id, self.val_edge_index,
         self.val_edge_type, self.val_exist_nodes,
         self.val_clustering_coefficient, self.val_bidirectional_links_ratio,
         self.val_hyper_edge_index) = self.get_final_data(type='val')

        (self.test_right, self.test_n_id, self.test_edge_index,
         self.test_edge_type, self.test_exist_nodes,
         self.test_clustering_coefficient, self.test_bidirectional_links_ratio,
         self.test_hyper_edge_index) = self.get_final_data(type='test')

        if len(self.graphs) > self.window_size and self.window_size != -1:
            print('window size is smaller than the number of snapshots, keep the last {} snapshots'.format(
                self.window_size))
            self.get_window_data()
        else:
            print(
                'window size is larger than the number of snapshots or window size is set to "-1", keep all snapshots')
            self.window_size = len(self.graphs)

    def get_window_data(self):
        attrs = [
            'train_n_id', 'train_edge_index', 'train_edge_type', 'train_exist_nodes',
            'train_clustering_coefficient', 'train_bidirectional_links_ratio', 'train_hyper_edge_index',
            'test_n_id', 'test_edge_index', 'test_edge_type', 'test_exist_nodes',
            'test_clustering_coefficient', 'test_bidirectional_links_ratio', 'test_hyper_edge_index',
            'val_n_id', 'val_edge_index', 'val_edge_type', 'val_exist_nodes',
            'val_clustering_coefficient', 'val_bidirectional_links_ratio', 'val_hyper_edge_index',
        ]
        for attr in attrs:
            setattr(self, attr, [_[-self.window_size:] for _ in getattr(self, attr)])

    def get_final_data(self, type):
        print('getting final {} data for {}'.format(type, self.dataset_name))
        input_nodes = None
        if type == 'train':
            input_nodes = self.train_idx
            shuffle = True
        elif type == 'val':
            input_nodes = self.val_idx
            shuffle = False
        elif type == 'test':
            input_nodes = self.test_idx
            shuffle = False
        else:
            raise Exception('type error')

        dir_path = r'./data/{}/final_data/{}/batch-size-{}/seed-{}/{}'.format(
            self.dataset_name, self.interval, self.batch_size, self.seed, type)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

        file_names = ['all_right', 'all_n_id', 'all_edge_index', 'all_edge_type',
                      'all_exist_nodes', 'all_clustering_coefficient',
                      'all_bidirectional_links_ratio', 'all_hyper_edge_index']
        data_dict = {name: {'path': os.path.join(dir_path, f'{name}.pt'), 'data': []}
                     for name in file_names}

        if all([os.path.exists(data_dict[name]['path']) for name in data_dict]):
            for name in data_dict:
                data_dict[name]['data'] = torch.load(data_dict[name]['path'], weights_only=False)
        else:
            loader = dataLoader(graphs=self.graphs, input_nodes=input_nodes,
                                batch_size=self.batch_size, shuffle=shuffle,
                                seed=self.seed, type=type, device=self.device)
            total_nodes_num = len(input_nodes)
            batch_size = self.batch_size
            num_batches = (total_nodes_num + batch_size - 1) // batch_size
            for i in range(0, total_nodes_num, batch_size):
                batch_idx = i // batch_size
                if batch_idx % 10 == 0:
                    print(f'  batch {batch_idx}/{num_batches}', flush=True)
                right = min(batch_size, total_nodes_num - i)
                data_dict['all_right']['data'].append(right)
                subgraph_list = loader.iterate()
                batch_n_id                   = [s.n_id.to('cpu')                       for s in subgraph_list]
                batch_edge_index             = [s.edge_index.to('cpu')                 for s in subgraph_list]
                batch_edge_type              = [s.edge_type.to('cpu')                  for s in subgraph_list]
                batch_exist_nodes            = [s.exist_nodes.to('cpu')                for s in subgraph_list]
                batch_clustering_coefficient = [s.clustering_coefficient.to('cpu')     for s in subgraph_list]
                batch_bidirectional_links_ratio = [s.bidirectional_links_ratio.to('cpu') for s in subgraph_list]
                batch_hyper_edge_index       = [s.hyper_edge_index.to('cpu')           for s in subgraph_list]
                data_dict['all_n_id']['data'].append(batch_n_id)
                data_dict['all_edge_index']['data'].append(batch_edge_index)
                data_dict['all_edge_type']['data'].append(batch_edge_type)
                data_dict['all_exist_nodes']['data'].append(batch_exist_nodes)
                data_dict['all_clustering_coefficient']['data'].append(batch_clustering_coefficient)
                data_dict['all_bidirectional_links_ratio']['data'].append(batch_bidirectional_links_ratio)
                data_dict['all_hyper_edge_index']['data'].append(batch_hyper_edge_index)
            for name in data_dict:
                torch.save(data_dict[name]['data'], data_dict[name]['path'])

        return (data_dict['all_right']['data'],
                data_dict['all_n_id']['data'],
                data_dict['all_edge_index']['data'],
                data_dict['all_edge_type']['data'],
                data_dict['all_exist_nodes']['data'],
                data_dict['all_clustering_coefficient']['data'],
                data_dict['all_bidirectional_links_ratio']['data'],
                data_dict['all_hyper_edge_index']['data'])


class dataLoader():
    """
    2-hop 子圖取樣器：
    - adj 放 GPU（供 sparse matmul 2-hop sampling）
    - edge_index/edge_type 留 CPU（避免 GPU OOM）
    - subgraph filter: CPU 向量化 boolean mask（無 Python for loop）
    - 建 subgraph 時同時預計算 Louvain hyper_edge_index（存入快取後不再重算）
    """

    def __init__(self, graphs, input_nodes, seed, batch_size, shuffle, type,
                 device='cpu'):
        self.batch_size = batch_size
        self.device     = device
        self.rng        = torch.Generator().manual_seed(seed)
        nodes           = input_nodes.cpu()
        if shuffle:
            perm  = torch.randperm(len(nodes), generator=self.rng)
            nodes = nodes[perm]
        self.batches = [nodes[i:i + batch_size]
                        for i in range(0, len(nodes), batch_size)]
        self.cursor = 0

        print(f'  [dataLoader] 建 adj（{len(graphs)} 張圖）...')
        self.adj_list   = []
        self.edge_list  = []
        self.graph_list = graphs
        for g in graphs:
            src = g.edge_index[0].cpu()
            dst = g.edge_index[1].cpu()
            et  = g.edge_type.cpu()
            N   = g.num_nodes
            vals = torch.ones(src.shape[0], dtype=torch.float32, device=device)
            adj  = torch.sparse_coo_tensor(
                torch.stack([dst.to(device), src.to(device)]), vals, (N, N)
            ).coalesce()
            self.adj_list.append(adj)
            self.edge_list.append((src, dst, et, N))
        print('  [dataLoader] 完成')

    def _2hop_subset(self, adj, seeds_gpu, N):
        seed_mask = torch.zeros(N, dtype=torch.float32, device=self.device)
        seed_mask[seeds_gpu] = 1.0
        hop1 = torch.mv(adj, seed_mask).clamp(max=1.0)
        hop2 = torch.mv(adj, hop1).clamp(max=1.0)
        return ((seed_mask + hop1 + hop2) > 0).nonzero(as_tuple=False).squeeze(1)

    def _build_subgraph(self, g_idx, subset_gpu):
        src_cpu, dst_cpu, et_cpu, N = self.edge_list[g_idx]
        graph      = self.graph_list[g_idx]
        subset_cpu = subset_gpu.cpu()

        in_subset = torch.zeros(N, dtype=torch.bool)
        in_subset[subset_cpu] = True
        mask  = in_subset[src_cpu] & in_subset[dst_cpu]
        src_f = src_cpu[mask]
        dst_f = dst_cpu[mask]
        et_f  = et_cpu[mask]

        g2l = torch.zeros(N, dtype=torch.long)
        g2l[subset_cpu] = torch.arange(len(subset_cpu), dtype=torch.long)

        sub = Data()
        sub.n_id       = subset_cpu
        sub.edge_index = torch.stack([g2l[src_f], g2l[dst_f]])
        sub.edge_type  = et_f
        sub.exist_nodes = graph.exist_nodes[subset_cpu] \
            if hasattr(graph, 'exist_nodes') else torch.ones(len(subset_cpu))
        sub.clustering_coefficient = graph.clustering_coefficient[subset_cpu] \
            if hasattr(graph, 'clustering_coefficient') else torch.zeros(len(subset_cpu), 1)
        sub.bidirectional_links_ratio = graph.bidirectional_links_ratio[subset_cpu] \
            if hasattr(graph, 'bidirectional_links_ratio') else torch.zeros(len(subset_cpu), 1)

        # 預計算 Louvain hyperedges（此處為預處理階段，結果會快取到磁碟）
        sub.hyper_edge_index = build_louvain_hyperedges(sub.edge_index, len(subset_cpu))

        return sub

    def iterate(self):
        if self.cursor >= len(self.batches):
            return None
        batch_nodes = self.batches[self.cursor]
        self.cursor += 1
        seeds_gpu = batch_nodes.to(self.device)
        results = []
        for i, adj in enumerate(self.adj_list):
            N = self.edge_list[i][3]
            subset_gpu = self._2hop_subset(adj, seeds_gpu, N)
            results.append(self._build_subgraph(i, subset_gpu))
        return results
