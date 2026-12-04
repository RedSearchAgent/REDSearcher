#!/usr/bin/env python3
"""
ReasoningDAG 3D可视化器
基于原有的WikidataGraph可视化器，适配ReasoningDAG数据结构
支持主链边和识别集边的差异化显示
"""

import random
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import networkx as nx
from dag import ReasoningDAG, DAGNode, DAGEdge
from typing import Dict, List, Optional, Set, Tuple
import colorsys


class ReasoningDAG3DVisualizer:
    """ReasoningDAG 3D可视化类 - 支持识别集边展示"""
    
    def __init__(self, dag: ReasoningDAG):
        self.dag = dag
        self.node_colors = {}
        self.highlighted_nodes = set()
        self.highlighted_edges = set()
        
        # 颜色配置 - 区分种子节点和识别集
        self.colors = {
            # 种子节点相关
            'seed_node': 'rgb(255, 100, 100)',            # 种子节点 - 红色
            
            # 识别集相关
            'distinguish_node': 'rgb(150, 150, 255)',     # 识别集节点 - 浅蓝色
            'distinguish_edge': 'rgb(100, 200, 255)',     # 识别集边 - 蓝色
            
            # 普通节点和边
            'normal_node': 'rgb(180, 180, 180)',          # 普通节点 - 灰色
            'normal_edge': 'rgba(125, 125, 125, 0.4)',    # 普通边 - 透明灰色
        }

    def _generate_color_palette(self, n_colors: int) -> List[str]:
        """生成颜色调色板"""
        colors = []
        golden_ratio = 0.618033988749
        h = random.random()
        
        for i in range(n_colors):
            h += golden_ratio
            h %= 1
            # 使用HSV色彩空间生成饱和度高、亮度适中的颜色
            rgb = colorsys.hsv_to_rgb(h, 0.7, 0.9)
            colors.append(f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})')
        
        return colors

    def highlight_seed_node(self):
        """高亮种子节点"""
        if self.dag.seed_entity:
            self.highlighted_nodes = {self.dag.seed_entity}
            print(f"✅ 种子节点已高亮: {self.dag.seed_entity}")
        
    def clear_highlight(self):
        """清除高亮"""
        self.highlighted_nodes = set()
        self.highlighted_edges = set()

    def _calculate_3d_layout(self, layout_type: str = 'spring') -> Dict:
        """计算3D布局"""
        G = nx.DiGraph()
        
        # 构建NetworkX图 - 包含所有节点和边
        for node_id in self.dag.nodes:
            G.add_node(node_id)
        

        
        # 添加识别集边
        for edge in self.dag.distinguish_edges:
            G.add_edge(edge.from_node, edge.to_node)
        
        if len(G.nodes()) == 0:
            return {}
        
        # 选择布局算法
        if layout_type == 'spring':
            pos_2d = nx.spring_layout(G, k=3, iterations=100, dim=2)
            # 扩展到3D
            pos = {}
            for node, (x, y) in pos_2d.items():
                # 根据节点类型决定Z坐标
                if node == self.dag.seed_entity:
                    z = 0  # 种子节点在中心
                else:
                    z = random.uniform(-1, 1)  # 其他节点随机分布
                pos[node] = (x * 10, y * 10, z)
                
        elif layout_type == 'hierarchical':
            # 分层布局 - 基于种子节点和识别集层次
            pos = {}
            
            # 种子节点在中心
            if self.dag.seed_entity:
                pos[self.dag.seed_entity] = (0, 0, 0)
            
            # 找到有识别集的节点，围绕种子节点分布
            nodes_with_distinguish = []
            for node_id, node in self.dag.nodes.items():
                if node_id != self.dag.seed_entity and node.distinguish_set:
                    nodes_with_distinguish.append(node_id)
            
            # 围绕种子节点分布有识别集的节点
            for i, node_id in enumerate(nodes_with_distinguish):
                angle = (2 * np.pi / len(nodes_with_distinguish)) * i
                radius = 8
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                z = random.uniform(-2, 2)
                pos[node_id] = (x, y, z)
            
            # 识别集节点围绕其父节点分布
            for node_id, node in self.dag.nodes.items():
                if node_id not in pos:
                    # 找到指向这个节点的识别集边
                    parent_nodes = []
                    for edge in self.dag.distinguish_edges:
                        if edge.to_node == node_id:
                            parent_nodes.append(edge.from_node)
                    
                    if parent_nodes and parent_nodes[0] in pos:
                        parent_x, parent_y, parent_z = pos[parent_nodes[0]]
                        # 在父节点周围分布
                        angle = random.uniform(0, 2 * np.pi)
                        radius = 4
                        x = parent_x + radius * np.cos(angle)
                        y = parent_y + radius * np.sin(angle)
                        z = parent_z + random.uniform(-1, 1)
                        pos[node_id] = (x, y, z)
                    else:
                        # 随机位置
                        pos[node_id] = (random.uniform(-10, 10), 
                                       random.uniform(-10, 10), 
                                   random.uniform(-5, 5))
        
        elif layout_type == 'sphere':
            # 球面布局
            pos = {}
            nodes = list(self.dag.nodes.keys())
            n = len(nodes)
            
            for i, node in enumerate(nodes):
                # 使用黄金螺旋分布
                theta = np.pi * (3 - np.sqrt(5)) * i
                y = 1 - (i / (n - 1)) * 2 if n > 1 else 0
                radius = np.sqrt(1 - y * y)
                x = np.cos(theta) * radius
                z = np.sin(theta) * radius
                pos[node] = (x * 15, y * 15, z * 15)
        
        else:
            # 默认随机3D布局
            pos = {}
            for node in self.dag.nodes:
                pos[node] = (random.uniform(-10, 10), 
                           random.uniform(-10, 10), 
                           random.uniform(-10, 10))
        
        return pos

    def _create_3d_nodes(self, pos: Dict, node_size_factor: float = 8) -> Dict:
        """创建3D节点 - 支持种子节点和识别集节点的差异化显示"""
        node_x, node_y, node_z = [], [], []
        node_colors, node_sizes, node_text, node_info = [], [], [], []
        
        for node_id, node in self.dag.nodes.items():
            if node_id in pos:
                x, y, z = pos[node_id]
                node_x.append(x)
                node_y.append(y)
                node_z.append(z)
                
                # 颜色逻辑 - 优先级: 种子节点 > 识别集 > 普通
                if node_id == self.dag.seed_entity:
                    color = self.colors['seed_node']          # 种子节点
                    node_text.append(f"🎯 {node.label}")
                elif node.distinguish_set:
                    color = self.colors['distinguish_node']   # 识别集节点
                    node_text.append(f"🔗 {node.label}")
                else:
                    color = self.colors['normal_node']        # 普通节点
                    node_text.append(node.label)
                
                node_colors.append(color)
                
                # 节点大小 - 种子节点最大
                size = node_size_factor
                if node_id == self.dag.seed_entity:
                    size *= 1.8
                elif node.distinguish_set:
                    size *= 1.2
                
                node_sizes.append(size)
                
                # 悬停信息
                hover_info = f"""
                <b>{node.label}</b><br>
                ID: {node_id}<br>
                类型: {node.type}<br>
                种子节点: {'是' if node_id == self.dag.seed_entity else '否'}
                """
                
                if node.distinguish_set:
                    distinguish_labels = [self.dag.node_labels.get(d_id, d_id) for d_id in node.distinguish_set]
                    hover_info += f"<br><b>🔗 识别集: {', '.join(distinguish_labels)}</b>"
                
                node_info.append(hover_info.strip())
        
        return {
            'x': node_x, 'y': node_y, 'z': node_z,
            'colors': node_colors, 'sizes': node_sizes,
            'text': node_text, 'info': node_info
        }

    def _create_3d_edges(self, pos: Dict) -> Dict:
        """创建3D边 - 仅处理识别集边"""
        distinguish_edge_x, distinguish_edge_y, distinguish_edge_z = [], [], []
        edge_info = []
        
        # 处理识别集边
        for edge in self.dag.distinguish_edges:
            if edge.from_node in pos and edge.to_node in pos:
                x0, y0, z0 = pos[edge.from_node]
                x1, y1, z1 = pos[edge.to_node]
                
                distinguish_edge_x.extend([x0, x1, None])
                distinguish_edge_y.extend([y0, y1, None])
                distinguish_edge_z.extend([z0, z1, None])
                
                # 边的信息
                from_label = self.dag.node_labels.get(edge.from_node, edge.from_node)
                to_label = self.dag.node_labels.get(edge.to_node, edge.to_node)
                edge_info.append(f"🔗 识别集: {from_label} ←→ {to_label} | {edge.wikidata_edge_description or '无描述'}")
        
        return {
            'distinguish': {'x': distinguish_edge_x, 'y': distinguish_edge_y, 'z': distinguish_edge_z},
            'info': edge_info
        }

    def _create_relation_labels_3d(self, pos: Dict) -> Dict:
        """创建3D关系标签"""
        label_x, label_y, label_z = [], [], []
        label_text, label_info = [], []
        
        # 识别集边标签
        for edge in self.dag.distinguish_edges:
            if edge.from_node in pos and edge.to_node in pos:
                x0, y0, z0 = pos[edge.from_node]
                x1, y1, z1 = pos[edge.to_node]
                
                # 计算边的中点
                mid_x = (x0 + x1) / 2
                mid_y = (y0 + y1) / 2
                mid_z = (z0 + z1) / 2
                
                label_x.append(mid_x)
                label_y.append(mid_y)
                label_z.append(mid_z)
                
                label_text.append(edge.relation_label)
                label_info.append(f"识别集关系: {edge.relation_label}<br>推理方向: {edge.reasoning_direction}")
        
        return {
            'x': label_x, 'y': label_y, 'z': label_z,
            'text': label_text, 'info': label_info
        }

    def create_3d_visualization(self, 
                              layout_type: str = 'hierarchical',
                              show_relation_labels: bool = True,
                              node_size_factor: float = 8,
                              width: int = 1200,
                              height: int = 800,
                              background_color: str = 'rgb(10, 10, 10)',
                              highlight_seed: bool = True) -> go.Figure:
        """创建3D可视化 - 支持种子节点高亮"""
        
        # 设置种子节点高亮
        if highlight_seed:
            self.highlight_seed_node()
        
        # 计算3D布局
        pos = self._calculate_3d_layout(layout_type)
        
        if not pos:
            print("无法生成布局，DAG中可能没有节点")
            return None
        
        # 创建节点数据
        node_data = self._create_3d_nodes(pos, node_size_factor)
        
        # 创建边数据
        edge_data = self._create_3d_edges(pos)
        
        # 创建图形对象列表
        traces = []
        
        # 添加识别集边
        if edge_data['distinguish']['x']:
            distinguish_edge_trace = go.Scatter3d(
                x=edge_data['distinguish']['x'], 
                y=edge_data['distinguish']['y'], 
                z=edge_data['distinguish']['z'],
                mode='lines',
                line=dict(color=self.colors['distinguish_edge'], width=2, dash='dash'),
                hoverinfo='none',
                showlegend=False,
                name='识别集边'
            )
            traces.append(distinguish_edge_trace)
        

        
        # 添加节点
        node_trace = go.Scatter3d(
            x=node_data['x'], y=node_data['y'], z=node_data['z'],
            mode='markers+text',
            marker=dict(
                size=node_data['sizes'],
                color=node_data['colors'],
                opacity=0.9,
                line=dict(color='white', width=2),
                symbol='circle'
            ),
            text=node_data['text'],
            textposition="middle center",
            textfont=dict(size=10, color='white'),
            hoverinfo='text',
            hovertext=node_data['info'],
            showlegend=False,
            name='实体'
        )
        traces.append(node_trace)
        
        # 添加关系标签
        if show_relation_labels:
            label_data = self._create_relation_labels_3d(pos)
            if label_data['x']:
                label_trace = go.Scatter3d(
                    x=label_data['x'], y=label_data['y'], z=label_data['z'],
                    mode='text',
                    text=label_data['text'],
                    textfont=dict(size=8, color='rgb(255, 200, 100)'),
                    hoverinfo='text',
                    hovertext=label_data['info'],
                    showlegend=False,
                    name='关系标签'
                )
                traces.append(label_trace)
        
        # 创建标题
        metadata = self.dag.get_metadata()
        title_text = f'Reasoning DAG 3D可视化<br><sub>种子实体: {self.dag.seed_entity}'
        title_text += f'<br>{metadata["total_nodes"]} 节点, {metadata["distinguish_edges_count"]} 识别集边'
        title_text += '</sub>'
        
        # 创建布局
        layout = go.Layout(
            title=dict(
                text=title_text,
                font=dict(size=18, color='white'),
                x=0.5
            ),
            scene=dict(
                xaxis=dict(
                    showbackground=True,
                    backgroundcolor=background_color,
                    gridcolor='rgb(50, 50, 50)',
                    showticklabels=False,
                    title=''
                ),
                yaxis=dict(
                    showbackground=True,
                    backgroundcolor=background_color,
                    gridcolor='rgb(50, 50, 50)',
                    showticklabels=False,
                    title=''
                ),
                zaxis=dict(
                    showbackground=True,
                    backgroundcolor=background_color,
                    gridcolor='rgb(50, 50, 50)',
                    showticklabels=False,
                    title=''
                ),
                bgcolor=background_color,
                camera=dict(
                    eye=dict(x=1.8, y=1.8, z=1.8),
                    center=dict(x=0, y=0, z=0),
                    up=dict(x=0, y=0, z=1)
                )
            ),
            paper_bgcolor=background_color,
            plot_bgcolor=background_color,
            font=dict(color='white'),
            showlegend=False,
            margin=dict(l=0, r=0, b=0, t=80),
            width=width,
            height=height,
            annotations=[
                dict(
                    text="🖱️ 拖拽旋转视角 | 🔍 滚轮缩放 | 👆 悬停查看详情<br>🎯 红色大节点=种子实体 | 🔗 蓝色虚线=识别集边",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.5, y=0.02,
                    xanchor='center', yanchor='bottom',
                    font=dict(color='gray', size=12)
                )
            ]
        )
        
        # 创建图形
        fig = go.Figure(data=traces, layout=layout)
        
        return fig

    def save_3d_html(self, 
                     filename: str = 'reasoning_dag_3d.html',
                     layout_type: str = 'hierarchical',
                     highlight_seed: bool = True,
                     **kwargs) -> Optional[str]:
        """
        保存3D可视化为HTML
        layout_type: 布局类型 ,'hierarchical' 表示分层结构布局, 'spring' 表示弹簧力导向布局, 'sphere' 表示球面分布布局
        """
        fig = self.create_3d_visualization(
            layout_type=layout_type, 
            highlight_seed=highlight_seed,
            **kwargs
        )
        
        if fig:
            config = {
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToAdd': ['pan3d', 'orbitRotation', 'tableRotation'],
                'toImageButtonOptions': {
                    'format': 'png',
                    'filename': 'reasoning_dag_3d',
                    'height': 800,
                    'width': 1200,
                    'scale': 2
                }
            }
            
            pyo.plot(fig, filename=filename, auto_open=False, config=config)
            
            print(f"🎯 ReasoningDAG 3D可视化已保存为 {filename}")
            
            return filename
        
        return None


if __name__ == "__main__":
    # 示例用法
    from .dag import ReasoningDAG, DAGNode, DAGEdge
    
    def create_sample_dag():
        """创建示例DAG"""
        dag = ReasoningDAG("Q5")  # 种子实体为"人类"
        
        # 添加节点
        nodes = [
            DAGNode("Q5", "人类", "entity", True, 0),
            DAGNode("Q76", "巴拉克·奥巴马", "entity", True, 1),
            DAGNode("Q30", "美国", "entity", True, 2),
            DAGNode("Q11696", "总统", "entity", False, -1, {"Q76"}),
            DAGNode("Q49122", "民主党", "entity", False, -1, {"Q76"}),
        ]
        
        for node in nodes:
            dag.add_node(node)
        
        # 添加主链边
        main_edges = [
            DAGEdge("Q5", "Q76", "P31", "instance of", "main_chain", "forward", "forward", "巴拉克·奥巴马 是 人类的实例"),
            DAGEdge("Q76", "Q30", "P27", "country of citizenship", "main_chain", "forward", "forward", "巴拉克·奥巴马 是 美国公民"),
        ]
        
        for edge in main_edges:
            dag.add_main_chain_edge(edge)
        
        # 添加识别集边
        distinguish_edges = [
            DAGEdge("Q76", "Q11696", "P39", "position held", "distinguish", "bidirectional", "forward", "巴拉克·奥巴马 担任 总统职位"),
            DAGEdge("Q76", "Q49122", "P102", "member of political party", "distinguish", "bidirectional", "forward", "巴拉克·奥巴马 是 民主党成员"),
        ]
        
        for edge in distinguish_edges:
            dag.add_distinguish_edge(edge)
        
        # 构建主链序列
        dag.build_main_chain_sequence()
        
        return dag
    
    # 创建并可视化示例DAG
    dag = create_sample_dag()
    visualizer = ReasoningDAG3DVisualizer(dag)
    
    print("=" * 60)
    print("🚀 生成ReasoningDAG 3D可视化")
    print("=" * 60)
    
    visualizer.save_3d_html(
        filename='reasoning_dag_3d_demo.html',
        layout_type='hierarchical',
        width=1400,
        height=900
    )
    
    print("\n✅ 生成完成！")
    print("📁 生成的文件: reasoning_dag_3d_demo.html")
    print("\n🎨 可视化说明:")
    print("  🚀 红色节点: 主链起始点")
    print("  🎯 绿色节点: 主链终点") 
    print("  ⭐ 金黄色节点: 主链中间节点")
    print("  🔗 浅蓝色节点: 识别集节点")
    print("  🧡 粗橙色线: 主推理链")
    print("  💙 蓝色虚线: 识别集边") 