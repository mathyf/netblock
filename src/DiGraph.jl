module DiGraph
export Edge, MultiDiGraph, add_fixed_edge!, add_normal_edge!, add_uniform_edge!, num_edges, sample_weights, build_zero_interdiction, add_interdiction, dijkstra, shortest_path_with_interdiction, print_graph

using Random

const EDGE_FIXED   = 1
const EDGE_NORMAL  = 2
const EDGE_UNIFORM = 3
const EDGE_BERNOULLI = 4
const EDGE_EXPONENTIAL = 5

mutable struct Edge
    id::Int
    src::Int
    dst::Int
    dist_type::Int
    p1::Float64
    p2::Float64
end

mutable struct MultiDiGraph
    n::Int
    out_edges::Vector{Vector{Int}}   # out_edges[u] stores edge ids going out of u
    edges::Vector{Edge}              # edges[id] is the edge with this id
end

function MultiDiGraph(n::Int)
    out_edges = [Int[] for _ in 1:n]
    edges = Edge[]
    return MultiDiGraph(n, out_edges, edges)
end

function check_vertex(g::MultiDiGraph, u::Int)
    if u < 1 || u > g.n
        error("Vertex $u is out of range 1:$(g.n).")
    end
end

function add_edge!(g::MultiDiGraph, u::Int, v::Int, dist_type::Int, p1::Float64, p2::Float64=0.0)
    check_vertex(g, u)
    check_vertex(g, v)

    if dist_type == EDGE_NORMAL && p2 < 0.0
        error("Normal distribution requires sigma >= 0.")
    end

    if dist_type == EDGE_UNIFORM && p2 < p1
        error("Uniform distribution requires upper bound >= lower bound.")
    end

    eid = length(g.edges) + 1
    e = Edge(eid, u, v, dist_type, p1, p2)

    push!(g.edges, e)
    push!(g.out_edges[u], eid)

    return eid
end

function add_fixed_edge!(g::MultiDiGraph, u::Int, v::Int, w::Float64)
    return add_edge!(g, u, v, EDGE_FIXED, w, 0.0)
end

function add_normal_edge!(g::MultiDiGraph, u::Int, v::Int, mu::Float64, sigma::Float64)
    return add_edge!(g, u, v, EDGE_NORMAL, mu, sigma)
end

function add_uniform_edge!(g::MultiDiGraph, u::Int, v::Int, a::Float64, b::Float64)
    return add_edge!(g, u, v, EDGE_UNIFORM, a, b)
end

function num_edges(g::MultiDiGraph)
    return length(g.edges)
end

function sample_edge_weight(e::Edge)
    if e.dist_type == EDGE_FIXED
        return e.p1
    elseif e.dist_type == EDGE_NORMAL
        return e.p1 + e.p2 * randn()
    elseif e.dist_type == EDGE_UNIFORM
        return e.p1 + (e.p2 - e.p1) * rand()
    elseif e.dist_type == EDGE_BERNOULLI
        return rand() < e.p1 ? 1.0 : 0.0
    elseif e.dist_type == EDGE_EXPONENTIAL
        return -log(rand()) * e.p1
    else
        error("Unknown dist_type $(e.dist_type).")
    end
end

function sample_weights(g::MultiDiGraph)
    realized = zeros(Float64, num_edges(g))
    for e in g.edges
        realized[e.id] = sample_edge_weight(e)
    end
    return realized
end

function build_zero_interdiction(g::MultiDiGraph)
    return zeros(Float64, num_edges(g))
end

function add_interdiction(realized::Vector{Float64}, interdiction::Vector{Float64}; verbose::Bool=false)
    if length(realized) != length(interdiction)
        error("Length mismatch between realized weights and interdiction.")
    end

    effective = realized .+ interdiction

    if verbose
        for i in eachindex(effective)
            if effective[i] < 0.0
                println("Dijkstra requires nonnegative effective weights. Edge $i has effective weight $(effective[i]).")
                break;
            end
        end
    end

    return effective
end

function dijkstra(g::MultiDiGraph, s::Int, t::Int, effective::Vector{Float64})
    check_vertex(g, s)
    check_vertex(g, t)

    if length(effective) != num_edges(g)
        error("Length of effective weights must equal number of edges.")
    end

    n = g.n
    dist = fill(Inf, n)
    visited = fill(false, n)
    prev_vertex = fill(0, n)
    prev_edge = fill(0, n)

    dist[s] = 0.0

    for _ in 1:n
        u = 0
        best = Inf

        # Find the unvisited vertex with smallest tentative distance
        for v in 1:n
            if !visited[v] && dist[v] < best
                best = dist[v]
                u = v
            end
        end

        if u == 0
            break
        end

        visited[u] = true

        if u == t
            break
        end

        # Relax all outgoing edges of u
        for eid in g.out_edges[u]
            e = g.edges[eid]
            v = e.dst
            new_dist = dist[u] + effective[eid]

            if new_dist < dist[v]
                dist[v] = new_dist
                prev_vertex[v] = u
                prev_edge[v] = eid
            end
        end
    end

    if !isfinite(dist[t])
        return (
            distance = Inf,
            vertex_path = Int[],
            edge_path = Int[]
        )
    end

    vertex_path = Int[]
    edge_path = Int[]

    cur = t
    pushfirst!(vertex_path, cur)

    while cur != s
        eid = prev_edge[cur]
        if eid == 0
            error("Path reconstruction failed.")
        end
        pushfirst!(edge_path, eid)
        cur = prev_vertex[cur]
        pushfirst!(vertex_path, cur)
    end

    return (
        distance = dist[t],
        vertex_path = vertex_path,
        edge_path = edge_path
    )
end

function shortest_path_with_interdiction(g::MultiDiGraph, s::Int, t::Int, realized::Vector{Float64}, interdiction::Vector{Float64})
    effective = add_interdiction(realized, interdiction)
    result = dijkstra(g, s, t, effective)

    return (
        distance = result.distance,
        vertex_path = result.vertex_path,
        edge_path = result.edge_path,
        realized_weights = realized,
        effective_weights = effective
    )
end

function print_graph(g::MultiDiGraph)
    println("n = ", g.n)
    println("number of edges = ", num_edges(g))
    for e in g.edges
        if e.dist_type == EDGE_FIXED
            println("edge ", e.id, ": ", e.src, " -> ", e.dst, ", fixed = ", e.p1)
        elseif e.dist_type == EDGE_NORMAL
            println("edge ", e.id, ": ", e.src, " -> ", e.dst, ", normal(mu=", e.p1, ", sigma=", e.p2, ")")
        elseif e.dist_type == EDGE_UNIFORM
            println("edge ", e.id, ": ", e.src, " -> ", e.dst, ", uniform(a=", e.p1, ", b=", e.p2, ")")
        elseif e.dist_type == EDGE_BERNOULLI
            println("edge ", e.id, ": ", e.src, " -> ", e.dst, ", bernoulli(p=", e.p1, ")")
        elseif e.dist_type == EDGE_EXPONENTIAL
            println("edge ", e.id, ": ", e.src, " -> ", e.dst, ", exponential(lambda=", e.p1, ")")
        end
    end
end

export expected_interdicted_distance, argmax_interdiction

function expected_interdicted_distance(g::MultiDiGraph, s::Int, t::Int, interdiction::Vector{Float64}, num_samples::Int=1000)
    total_distance = 0.0

    for _ in 1:num_samples
        result = shortest_path_with_interdiction(g, s, t, sample_weights(g), interdiction)
        total_distance += result.distance
    end

    return total_distance / num_samples
end

function argmax_interdiction(g::MultiDiGraph, s::Int, t::Int, actions::Vector{Vector{Float64}}, num_samples::Int=1000)
    best_distance = expected_interdicted_distance(g, s, t, zeros(Float64, num_edges(g)), num_samples)
    id = 0

    for eid in 1:length(actions)
        interdiction = actions[eid]
        distance = expected_interdicted_distance(g, s, t, interdiction, num_samples)

        if distance > best_distance
            best_distance = distance
            id = eid
        end
    end

    return id, best_distance
end


export generate_layered_graph, generate_grid_graph

# Add one edge with a chosen weight model
function add_random_weight_edge!(g::MultiDiGraph, u::Int, v::Int;
                                 weight_type::Symbol = :uniform,
                                 p1::Float64 = 1.0,
                                 p2::Float64 = 5.0)
    if weight_type == :fixed
        return add_fixed_edge!(g, u, v, p1)
    elseif weight_type == :normal
        return add_normal_edge!(g, u, v, p1, p2)
    elseif weight_type == :uniform
        return add_uniform_edge!(g, u, v, p1, p2)
    elseif weight_type == :bernoulli
        return add_edge!(g, u, v, EDGE_BERNOULLI, p1, 0.0)
    elseif weight_type == :exponential
        return add_edge!(g, u, v, EDGE_EXPONENTIAL, p1, 0.0)
    else
        error("Unknown weight_type: $weight_type")
    end
end

# Check whether there exists a directed path from s to t
function has_path(g::MultiDiGraph, s::Int, t::Int)
    check_vertex(g, s)
    check_vertex(g, t)

    visited = fill(false, g.n)
    stack = [s]
    visited[s] = true

    while !isempty(stack)
        u = pop!(stack)

        if u == t
            return true
        end

        for eid in g.out_edges[u]
            v = g.edges[eid].dst
            if !visited[v]
                visited[v] = true
                push!(stack, v)
            end
        end
    end

    return false
end
# Return the vertex ids of layer l, where l = 1, 2, ..., L
function get_layer_nodes(L::Int, B::Int, l::Int)
    if l < 1 || l > L
        error("Layer index out of range.")
    end
    start_id = 2 + (l - 1) * B
    end_id = start_id + B - 1
    return collect(start_id:end_id)
end

# Generate layered graph following the Ryzhov-style construction
# source = 1
# destination = L * B + 2
function generate_layered_graph_fixed_degree(L::Int, B::Int, c::Int;
                                             weight_type::Symbol = :uniform,
                                             p1::Float64 = 1.0,
                                             p2::Float64 = 5.0)

    if L <= 0
        error("L must be positive.")
    end
    if B <= 0
        error("B must be positive.")
    end
    if c <= 0
        error("c must be positive.")
    end
    if c > B
        error("c cannot exceed B, because each node chooses c distinct nodes in the next layer.")
    end

    n = L * B + 2
    source = 1
    destination = n

    g = MultiDiGraph(n)

    # Store all layers
    layers = Vector{Vector{Int}}(undef, L)
    for l in 1:L
        layers[l] = get_layer_nodes(L, B, l)
    end

    # Source -> every node in first layer
    for v in layers[1]
        add_random_weight_edge!(g, source, v;
                                weight_type=weight_type,
                                p1=p1, p2=p2)
    end

    # Between consecutive layers:
    # each node chooses c distinct nodes in the next layer
    for l in 1:(L - 1)
        next_layer = layers[l + 1]
        for u in layers[l]
            chosen_idx = randperm(B)[1:c]
            for idx in chosen_idx
                v = next_layer[idx]
                add_random_weight_edge!(g, u, v;
                                        weight_type=weight_type,
                                        p1=p1, p2=p2)
            end
        end
    end

    # Every node in last layer -> destination
    for u in layers[L]
        add_random_weight_edge!(g, u, destination;
                                weight_type=weight_type,
                                p1=p1, p2=p2)
    end

    return g, source, destination
end

# Convert (r, c) to vertex id
function grid_id(r::Int, c::Int, cols::Int)
    return (r - 1) * cols + c
end

# Generate a directed grid graph
# Each node has edges to the right and downward neighbor
function generate_grid_graph(rows::Int, cols::Int;
                             weight_type::Symbol = :uniform,
                             p1::Float64 = 1.0,
                             p2::Float64 = 5.0)

    if rows <= 0 || cols <= 0
        error("rows and cols must be positive.")
    end

    n = rows * cols
    g = MultiDiGraph(n)

    for r in 1:rows
        for c in 1:cols
            u = grid_id(r, c, cols)

            if c < cols
                v = grid_id(r, c + 1, cols)
                add_random_weight_edge!(g, u, v;
                                        weight_type=weight_type,
                                        p1=p1, p2=p2)
            end

            if r < rows
                v = grid_id(r + 1, c, cols)
                add_random_weight_edge!(g, u, v;
                                        weight_type=weight_type,
                                        p1=p1, p2=p2)
            end
        end
    end

    s = 1
    t = n
    return g, s, t
end



end #module Graph