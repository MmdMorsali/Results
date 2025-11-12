import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from utils.metrics import get_link_classification_metrics
from utils.utils import NegativeEdgeSampler, NeighborSampler
from utils.DataLoader import Data


def evaluate_model_link_classification(model_name: str, model: nn.Module, neighbor_sampler: NeighborSampler, evaluate_idx_data_loader: DataLoader,
                                     evaluate_neg_edge_sampler: NegativeEdgeSampler, evaluate_data: Data, loss_func: nn.Module,
                                     num_neighbors: int = 20, time_gap: int = 2000,
                                     # --- NEW ARGUMENT FOR RAG ---
                                     retrieved_indices: np.ndarray = None):
    """
    evaluate models on the link classification task
    """
    assert evaluate_neg_edge_sampler.seed is not None
    evaluate_neg_edge_sampler.reset_random_state()

    model[0].set_neighbor_sampler(neighbor_sampler)
    model.eval()

    with torch.no_grad():
        evaluate_losses, evaluate_metrics = [], []
        evaluate_predicts, evaluate_labels = [], []
        evaluate_idx_data_loader_tqdm = tqdm(evaluate_idx_data_loader, ncols=120)
        
        for batch_idx, evaluate_data_indices in enumerate(evaluate_idx_data_loader_tqdm):
            evaluate_data_indices = evaluate_data_indices.numpy()
            batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                evaluate_data.src_node_ids[evaluate_data_indices], evaluate_data.dst_node_ids[evaluate_data_indices], \
                evaluate_data.node_interact_times[evaluate_data_indices], evaluate_data.edge_ids[evaluate_data_indices],\
                evaluate_data.labels[evaluate_data_indices]
            
            # --- MODIFIED SECTION TO HANDLE RAG4DyG_KT ---
            if model_name == 'RAG4DyG_KT':
                assert retrieved_indices is not None, "retrieved_indices must be provided for RAG4DyG_KT model"
                batch_retrieved_indices = retrieved_indices[evaluate_data_indices]
                batch_src_node_embeddings, batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                      dst_node_ids=batch_dst_node_ids,
                                                                      node_interact_times=batch_node_interact_times,
                                                                      edge_ids=batch_edge_ids,
                                                                      retrieved_indices=batch_retrieved_indices)
            # --- END OF MODIFIED SECTION ---
            elif model_name in ['DyGKT','DKT','AKT','CTNCM','simpleKT']:
                batch_src_node_embeddings,batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                    edge_ids=batch_edge_ids,
                                                                    node_interact_times=batch_node_interact_times,
                                                                    dst_node_ids=batch_dst_node_ids)
            elif model_name in ['QIKT','IEKT','IPKT','DIMKT']:
                 batch_src_node_embeddings, batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                    dst_node_ids=batch_dst_node_ids,
                                                                    node_interact_times=batch_node_interact_times,
                                                                    edge_ids=batch_edge_ids)
            elif model_name in ['TGAT']:
                batch_src_node_embeddings, batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                    dst_node_ids=batch_dst_node_ids,
                                                                    node_interact_times=batch_node_interact_times,
                                                                    num_neighbors=num_neighbors)
            elif model_name in ['TGN']:
                batch_src_node_embeddings, batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                    dst_node_ids=batch_dst_node_ids,
                                                                    node_interact_times=batch_node_interact_times,
                                                                    edge_ids=batch_edge_ids,
                                                                    edges_are_positive=True,
                                                                    num_neighbors=num_neighbors)
            elif model_name in ['DyGFormer']:
                batch_src_node_embeddings, batch_dst_node_embeddings = \
                    model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                    dst_node_ids=batch_dst_node_ids,
                                                                    node_interact_times=batch_node_interact_times)
            else:
                raise ValueError(f"Wrong value for model_name {model_name}!")
            
            predicts = model[1](batch_src_node_embeddings,batch_dst_node_embeddings).squeeze(dim=-1).sigmoid()
            labels = torch.from_numpy(batch_labels).float().to(predicts.device)
            
            loss = loss_func(input=predicts, target=labels)
            evaluate_losses.append(loss.item())

            evaluate_predicts.append(predicts)
            evaluate_labels.append(labels)
            
        evaluate_predict = torch.cat(evaluate_predicts, dim=0)
        evaluate_label = torch.cat(evaluate_labels, dim=0)
        
        evaluate_metrics.append(get_link_classification_metrics(predicts=evaluate_predict, labels=evaluate_label))

    return evaluate_losses, evaluate_metrics
