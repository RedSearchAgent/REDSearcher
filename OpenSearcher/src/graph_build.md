// ===== 数据结构定义 =====
Graph:
  - wikidata_edges: 存储从Wikidata查询的原始三元组边
  - main_chain_edges: 存储主推理链的边  
  - distinguish_edges: 存储识别集到节点的边
  
  // 缓存数据
  - neighbor_cache: 缓存节点的邻居信息 {node_id: [(neighbor_id, relation_type), ...]}
  - distinguish_cache: 缓存节点的识别集 {node_id: distinguish_set}
  - distinguish_with_constraint_cache: 缓存带约束的识别集 {(node_id, required_triple): distinguish_set}

Node:
  - entity_id: 实体ID
  - distinguish_set: 最小识别邻居集合（可能为空）
  - is_main_chain: 是否在主链上
  - depth: 在主链中的深度

// ===== 图缓存接口 =====
function Graph.get_neighbors_cached(node_id):
    // 获取节点邻居（带缓存）
    if node_id not in self.neighbor_cache:
        neighbors = get_wikidata_neighbors_with_relations(node_id)  // 高成本调用
        self.neighbor_cache[node_id] = neighbors
        
        // 同时存储到wikidata_edges
        for (neighbor, relation_type) in neighbors:
            self.add_wikidata_edge(node_id, neighbor, relation_type)
    
    return self.neighbor_cache[node_id]

function Graph.get_distinguish_set_cached(node_id, required_triple=null):
    // 获取识别集（带缓存）
    if required_triple is null:
        cache_key = node_id
        if cache_key not in self.distinguish_cache:
            // 使用已缓存的邻居信息，避免重复查询
            neighbors = self.get_neighbors_cached(node_id)  // 复用缓存的邻居信息
            distinguish_set = get_minimal_distinguishing_set(node_id, neighbors)  // 不再重复查询
            self.distinguish_cache[cache_key] = distinguish_set
        return self.distinguish_cache[cache_key]
    else:
        cache_key = (node_id, required_triple)
        if cache_key not in self.distinguish_with_constraint_cache:
            // 使用已缓存的邻居信息，避免重复查询
            neighbors = self.get_neighbors_cached(node_id)  // 复用缓存的邻居信息
            distinguish_set = get_minimal_distinguishing_set(node_id, neighbors, required_triple)  // 不再重复查询
            self.distinguish_with_constraint_cache[cache_key] = distinguish_set
        return self.distinguish_with_constraint_cache[cache_key]

function Graph.add_distinguish_edges_for_node(node_id):
    // 为节点添加识别集边（如果尚未添加）
    distinguish_set = self.get_distinguish_set_cached(node_id)
    if distinguish_set is not empty:
        for each distinguish_node in distinguish_set:
            self.add_distinguish_edge(distinguish_node, node_id)

// ===== 辅助函数 =====
function is_valid_next_node(candidate_node, main_chain, graph):
    // 检查候选节点是否合法
    forbidden_nodes = set()
    
    // 添加所有主链节点到禁止集合
    for each node in main_chain:
        forbidden_nodes.add(node)
    
    // 添加所有主链节点的distinguish set到禁止集合
    for each node in main_chain:
        distinguish_set = graph.get_distinguish_set_cached(node)
        if distinguish_set is not empty:
            for each distinguish_node in distinguish_set:
                forbidden_nodes.add(distinguish_node)
    
    return candidate_node not in forbidden_nodes

// ===== 主算法 =====
function build_reasoning_dag(seed_entity, target_chain_length, max_expand_length, expand_prob):
    
    // 初始化
    graph = new Graph()
    main_chain = [seed_entity]
    failed_nodes = set()
    
    // ===== 阶段1：构建主推理链 =====
    current_node = seed_entity
    current_depth = 0
    
    while current_depth < target_chain_length - 1:
        
        // 获取当前节点的所有邻居（使用缓存）
        neighbor_relations = graph.get_neighbors_cached(current_node)
        
        // 验证当前节点的distinguish set（对于非种子节点需要验证约束）
        if current_depth == 0:
            distinguish_set = graph.get_distinguish_set_cached(current_node)
        else:
            // 对于非种子节点，需要验证上一个节点到当前节点的关系
            previous_node = main_chain[current_depth - 1]
            required_triple = (previous_node, current_node, get_relation_type(previous_node, current_node, graph))
            distinguish_set = graph.get_distinguish_set_cached(current_node, required_triple)
        
        if distinguish_set is not empty:
            graph.add_distinguish_edges_for_node(current_node)
        else:
            // 当前节点无法找到满足条件的distinguishing set，标记为失败
            if current_depth == 0:
                return FAILURE  // 种子节点就无法扩展
            failed_nodes.add(current_node)
            // 回溯到上一节点
            main_chain.pop()
            current_node = main_chain.last()
            current_depth = main_chain.length - 1
            continue
        
        // 获取候选节点并尝试扩展
        success = try_expand_main_chain(current_node, main_chain, current_depth, 
                                       neighbor_relations, failed_nodes, graph)
        
        if success:
            current_node = main_chain.last()
            current_depth = main_chain.length - 1
        else:
            // 扩展失败，回溯
            if main_chain.length == 1:
                return FAILURE  // 无法构建链
            
            failed_nodes.add(current_node)
            main_chain.pop()
            current_node = main_chain.last()
            current_depth = main_chain.length - 1
    
    // ===== 阶段2：扩展识别集节点 =====
    for each node in main_chain:
        expand_distinguish_nodes(node, graph, max_expand_length, expand_prob, failed_nodes)
    
    return graph, main_chain

function try_expand_main_chain(current_node, main_chain, current_depth, 
                              neighbor_relations, failed_nodes, graph):
    
    // 获取所有候选节点
    candidates = []
    for (neighbor, relation_type) in neighbor_relations:
        if neighbor not in failed_nodes and 
           is_valid_next_node(neighbor, main_chain, graph):
            candidates.add((neighbor, relation_type))
    
    if candidates is empty:
        return false  // 没有有效候选节点
    
    // 随机打乱候选节点队列
    shuffle(candidates)
    
    // 依次尝试每个候选节点
    for (candidate_node, relation_type) in candidates:
        
        // 构造required_triple并检查candidate_node是否有满足条件的distinguishing set
        required_triple = (current_node, candidate_node, relation_type)
        candidate_distinguish_set = graph.get_distinguish_set_cached(candidate_node, required_triple)
        
        if candidate_distinguish_set is not empty:
            // 成功找到有效的下一个节点
            main_chain.add(candidate_node)
            graph.add_main_chain_edge(current_node, candidate_node, relation_type)
            return true
        else:
            // 该候选节点无法满足distinguishing set约束，标记为失败
            failed_nodes.add(candidate_node)
    
    return false  // 所有候选节点都失败

function get_relation_type(from_node, to_node, graph):
    // 从缓存的邻居信息中查找关系类型
    neighbors = graph.get_neighbors_cached(from_node)
    for (neighbor, relation_type) in neighbors:
        if neighbor == to_node:
            return relation_type
    return null

function expand_distinguish_nodes(base_node, graph, max_expand_length, expand_prob, failed_nodes):
    // 获取该节点的识别集（使用缓存）
    distinguish_set = graph.get_distinguish_set_cached(base_node)
    
    if distinguish_set is empty:
        return  // 无法扩展，直接返回
    
    for each distinguish_node in distinguish_set:
        // 按概率决定是否扩展此识别节点
        if random() < expand_prob:
            expand_node_recursively(distinguish_node, graph, 1, max_expand_length, 
                                  expand_prob, failed_nodes, [base_node])

function expand_node_recursively(current_node, graph, current_expand_depth, 
                                max_expand_length, expand_prob, failed_nodes, expand_chain):
    
    if current_expand_depth >= max_expand_length:
        return  // 达到最大扩展深度
    
    // 获取当前节点的邻居（使用缓存）
    neighbor_relations = graph.get_neighbors_cached(current_node)
    
    // 获取识别集（使用缓存）
    distinguish_set = graph.get_distinguish_set_cached(current_node)
    if distinguish_set is empty:
        return  // 无法继续扩展，但这在扩展阶段是可接受的
    
    graph.add_distinguish_edges_for_node(current_node)
    
    // 尝试继续扩展
    for each distinguish_node in distinguish_set:
        next_expand_prob = expand_prob ^ (current_expand_depth + 1)  // 概率递减
        
        if random() < next_expand_prob and 
           distinguish_node not in failed_nodes and
           distinguish_node not in expand_chain:  // 避免在扩展链中形成环
            
            new_expand_chain = expand_chain + [current_node]
            expand_node_recursively(distinguish_node, graph, current_expand_depth + 1,
                                  max_expand_length, expand_prob, failed_nodes, new_expand_chain)