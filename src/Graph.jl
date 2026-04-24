module Graph

export Edge, MultiGraph,
       add_fixed_edge!, add_normal_edge!, add_uniform_edge!,
       num_edges, sample_weights, build_zero_interdiction,
       add_interdiction, dijkstra, shortest_path_with_interdiction,
       print_graph, expected_interdicted_distance, argmax_interdiction,
       generate_er_graph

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

mutable struct MultiGraph
    n::Int
    adj_edges::Vector{Vector{Int}}   # adj_edges[u] stores incident edge ids of vertex u
    edges::Vector{Edge}              # edges[id] is the undirected edge with this id
end


function MultiGraph(n::Int)
    adj_edges = [Int[] for _ in 1:n]
    edges = Edge[]
    return MultiGraph(n, adj_edges, edges)
end

function check_vertex(g::MultiGraph, u::Int)
    if u < 1 || u > g.n
        error("Vertex $u is out of range 1:$(g.n).")
    end
end

function add_edge!(g::MultiGraph, u::Int, v::Int, dist_type::Int, p1::Float64, p2::Float64 = 0.0)
    check_vertex(g, u)
    check_vertex(g, v)

    if u == v
        error("Self-loop is not supported.")
    end

    if dist_type == EDGE_NORMAL && p2 < 0.0
        error("Normal distribution requires sigma >= 0.")
    end

    if dist_type == EDGE_UNIFORM && p2 < p1
        error("Uniform distribution requires upper bound >= lower bound.")
    end

    if dist_type == EDGE_BERNOULLI && (p1 < 0.0 || p1 > 1.0)
        error("Bernoulli distribution requires probability in [0, 1].")
    end

    if dist_type == EDGE_EXPONENTIAL && p1 <= 0.0
        error("Exponential distribution requires rate parameter > 0.")
    end

    eid = length(g.edges) + 1
    e = Edge(eid, u, v, dist_type, p1, p2)

    push!(g.edges, e)
    push!(g.adj_edges[u], eid)
    push!(g.adj_edges[v], eid)

    return eid
end

function add_fixed_edge!(g::MultiGraph, u::Int, v::Int, w::Float64)
    return add_edge!(g, u, v, EDGE_FIXED, w, 0.0)
end

function add_normal_edge!(g::MultiGraph, u::Int, v::Int, mu::Float64, sigma::Float64)
    return add_edge!(g, u, v, EDGE_NORMAL, mu, sigma)
end

function add_uniform_edge!(g::MultiGraph, u::Int, v::Int, a::Float64, b::Float64)
    return add_edge!(g, u, v, EDGE_UNIFORM, a, b)
end

function add_bernoulli_edge!(g::MultiGraph, u::Int, v::Int, p::Float64)
    return add_edge!(g, u, v, EDGE_BERNOULLI, p, 0.0)
end

function add_exponential_edge!(g::MultiGraph, u::Int, v::Int, rate::Float64)
    return add_edge!(g, u, v, EDGE_EXPONENTIAL, rate, 0.0)
end

function num_edges(g::MultiGraph)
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
        return randexp() / e.p1
    else
        error("Unknown dist_type $(e.dist_type).")
    end
end

# Sample one realized weight for each undirected edge
function sample_weights(g::MultiGraph)
    realized = zeros(Float64, num_edges(g))
    for e in g.edges
        realized[e.id] = sample_edge_weight(e)
    end
    return realized
end

# Build one interdiction value for each undirected edge
function build_zero_interdiction(g::MultiGraph)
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

using MathOptInterface
using JuMP, HiGHS
const MOI = MathOptInterface
export strong_action_set, generate_strong_interdiction_action
function generate_strong_interdiction_action(g::MultiGraph, s::Int, t::Int, max_iter::Int64, cost_vector::Vector{Float64}, budget::Float64=10.0, optimizer = HiGHS.Optimizer; verbose::Bool=false)

    num_edges = length(g.edges)
    for c in cost_vector
        if c <= 0.0
            error("Cost vector must be positive.")
        end
    end
    action = build_zero_interdiction(g)

    chosen_time = zeros(Int, num_edges)
    for _ = 1 : max_iter
        effective = sample_weights(g)
        path = dijkstra(g, s, t, effective).edge_path
        for eid in path
            chosen_time[eid] += 1
        end
    end
    
    model = Model(optimizer)
    set_silent(model)
    @variable(model, 0.0 <= alpha[1:num_edges] <= budget)
    @constraint(model, sum(cost_vector[i] * alpha[i] for i in 1:num_edges) <= budget)

    # Objective: maximize distance from source to sink
    @objective(model, Max, sum(chosen_time[i] * alpha[i] / max_iter for i in 1:num_edges))

    optimize!(model)
    ts = termination_status(model)
    if ts != MOI.OPTIMAL
        error("Optimization failed with status $ts.")
    end
    action = value.(alpha)
    if verbose
        println("Optimization status: ", ts)
        println("Optimal objective value: ", objective_value(model))
        println("Cost vector: ", cost_vector)
        println("Chosen interdiction action: ", action)
        println("Expected path frequency: ", chosen_time / max_iter)
        println("budget used: ", sum(cost_vector[i] * action[i] for i in 1:num_edges))
        println("sum of interdiction action: ", sum(action))
        println("interdiction performance:", expected_interdicted_distance(g, s, t, action, 1000))
    end
    return action
end

function strong_action_set(
    g::MultiGraph,
    s::Int,
    t::Int,
    max_iter::Int64,
    cost_vector::Vector{Float64},
    budget::Float64 = 10.0,
    num_actions::Int = 10
)
    action_set = Vector{Vector{Float64}}()
    trynum = 0

    while length(action_set) < num_actions
        trynum += 1
        action = generate_strong_interdiction_action(
            g, s, t, max_iter, cost_vector, budget; verbose=false
        )

        dup = any(existing -> sum(abs.(action .- existing)) < 1e-6, action_set)

        if !dup
            push!(action_set, action)
        end
    end

    println("Generated $num_actions unique strong interdiction actions after $trynum tries.")
    return action_set
end

# Return the other endpoint of an undirected edge
function other_endpoint(e::Edge, u::Int)
    if e.src == u
        return e.dst
    elseif e.dst == u
        return e.src
    else
        error("Vertex $u is not incident to edge $(e.id).")
    end
end

function dijkstra(g::MultiGraph, s::Int, t::Int, effective::Vector{Float64})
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

        # Relax all incident edges of u
        for eid in g.adj_edges[u]
            e = g.edges[eid]
            v = other_endpoint(e, u)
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

function shortest_path_with_interdiction(g::MultiGraph, s::Int, t::Int, realized::Vector{Float64}, interdiction::Vector{Float64})
    #realized = sample_weights(g)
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

function print_graph(g::MultiGraph)
    println("n = ", g.n)
    println("number of undirected edges = ", num_edges(g))
    for e in g.edges
        if e.dist_type == EDGE_FIXED
            println("edge ", e.id, ": ", e.src, " -- ", e.dst, ", fixed = ", e.p1)
        elseif e.dist_type == EDGE_NORMAL
            println("edge ", e.id, ": ", e.src, " -- ", e.dst,
                    ", normal(mu=", e.p1, ", sigma=", e.p2, ")")
        elseif e.dist_type == EDGE_UNIFORM
            println("edge ", e.id, ": ", e.src, " -- ", e.dst,
                    ", uniform(a=", e.p1, ", b=", e.p2, ")")
        elseif e.dist_type == EDGE_BERNOULLI
            println("edge ", e.id, ": ", e.src, " -- ", e.dst,
                    ", bernoulli(p=", e.p1, ")")
        elseif e.dist_type == EDGE_EXPONENTIAL
            println("edge ", e.id, ": ", e.src, " -- ", e.dst,
                    ", exponential(rate=", e.p1, ")")
        end
    end
end

export generate_cost_vector
function generate_cost_vector(g::MultiGraph, budget::Float64 = 10.0)
    num_edges = length(g.edges)
    cost_vector = ones(Float64, num_edges)  # default cost vector with all costs = 0
    cost_vector .+= 9 * rand(num_edges)
    cost_vector ./= sum(cost_vector)
    cost_vector .*= budget  # scale to make sure the average cost is around budget / num_edges
    return cost_vector
end


export save_graph, load_graph, save_actions, load_actions
function save_graph(g::MultiGraph, s::Int, t::Int, filename::String)
    open(filename, "w") do io
        println(io, g.n, " ", num_edges(g), " ", s, " ", t)
        for e in g.edges
            println(io, e.src, " ", e.dst, " ", e.dist_type, " ", e.p1, " ", e.p2)
        end
    end
end

function load_graph(filename::String)
    open(filename, "r") do io
        line = readline(io)
        parts = split(line)
        n = parse(Int, parts[1])
        m = parse(Int, parts[2])
        s = parse(Int, parts[3])
        t = parse(Int, parts[4])

        g = MultiGraph(n)

        for _ in 1:m
            line = readline(io)
            parts = split(line)
            src = parse(Int, parts[1])
            dst = parse(Int, parts[2])
            dist_type = parse(Int, parts[3])
            p1 = parse(Float64, parts[4])
            p2 = parse(Float64, parts[5])
            add_edge!(g, src, dst, dist_type, p1, p2)
        end

        return g, s, t
    end
end

function save_actions(action_set::Vector{Vector{Float64}}, filename::String)
    open(filename, "w") do io
        println(io, length(action_set), " ", length(action_set[1]))
        for action in action_set
            println(io, join(action, " "))
        end
    end
end

function load_actions(filename::String)
    open(filename, "r") do io
        line = readline(io)
        parts = split(line)
        num_actions = parse(Int, parts[1])
        action_length = parse(Int, parts[2])

        action_set = Vector{Vector{Float64}}()

        for _ in 1:num_actions
            line = readline(io)
            parts = split(line)
            action = [parse(Float64, x) for x in parts]
            if length(action) != action_length
                error("Action length mismatch in file.")
            end
            push!(action_set, action)
        end

        return action_set
    end
end

function expected_interdicted_distance(g::MultiGraph, s::Int, t::Int,
                                       interdiction::Vector{Float64},
                                       num_samples::Int = 1000)
    total_distance = 0.0

    for _ in 1:num_samples
        result = shortest_path_with_interdiction(g, s, t, sample_weights(g), interdiction)
        total_distance += result.distance
    end

    return total_distance / num_samples
end

function argmax_interdiction(g::MultiGraph, s::Int, t::Int,
                             actions::Vector{Vector{Float64}},
                             num_samples::Int = 1000, verbose::Bool=false)
    best_distance = expected_interdicted_distance(
        g, s, t, zeros(Float64, num_edges(g)), num_samples
    )
    best_id = 0
    tmp = []
    for i in eachindex(actions)
        interdiction = actions[i]

        if length(interdiction) != num_edges(g)
            error("Action $i has wrong length.")
        end

        distance = expected_interdicted_distance(g, s, t, interdiction, num_samples)
        push!(tmp, distance)
        if distance > best_distance
            best_distance = distance
            best_id = i
        end
    end
    if verbose
        println("Gap:")
        for i in eachindex(actions)
            println("Action $i: expected interdicted distance = $(tmp[i]), gap = $(tmp[i] - best_distance)")
        end
    end
    return best_id, best_distance
end

# Add one undirected edge with a chosen weight model
function add_random_weight_edge!(g::MultiGraph, u::Int, v::Int;
                                 weight_type::Symbol = :uniform,
                                 p1::Float64 = 1.0,
                                 p2::Float64 = 5.0)
    if weight_type == :fixed
        return add_fixed_edge!(g, u, v, p1)
    elseif weight_type == :normal
        return add_normal_edge!(g, u, v, p1, p2)
    elseif weight_type == :uniform
        if p2 < p1
            tmp = p1
            p1 = p2
            p2 = tmp
        end
        return add_uniform_edge!(g, u, v, p1, p2)
    elseif weight_type == :bernoulli
        return add_bernoulli_edge!(g, u, v, p1)
    elseif weight_type == :exponential
        return add_exponential_edge!(g, u, v, p1)
    else
        error("Unknown weight_type: $weight_type")
    end
end

# Check whether there exists a path from s to t in an undirected graph
function has_path(g::MultiGraph, s::Int, t::Int)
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

        for eid in g.adj_edges[u]
            e = g.edges[eid]
            v = other_endpoint(e, u)
            if !visited[v]
                visited[v] = true
                push!(stack, v)
            end
        end
    end

    return false
end

# Generate an undirected Erdős–Rényi graph
function generate_er_graph(n::Int, p::Float64;
                           weight_type::Symbol = :uniform,
                           random::Bool = true,
                           p1::Float64 = 1.0,
                           p2::Float64 = 5.0,
                           max_retry::Int = 1000)

    if n <= 0
        error("n must be positive.")
    end

    if p < 0.0 || p > 1.0
        error("p must be in [0, 1].")
    end

    for _ in 1:max_retry
        g = MultiGraph(n)

        for u in 1:n
            for v in (u + 1):n
                if rand() < p
                    if random
                        add_random_weight_edge!(g, u, v;
                                            weight_type=weight_type,
                                            p1=rand(), p2=p2)
                    else
                        add_random_weight_edge!(g, u, v;
                                            weight_type = weight_type,
                                            p1 = p1, p2 = p2)
                    end
                end
            end
        end

        if has_path(g, 1, n)
            return g, 1, n
        end
    end

    error("Failed to generate a connected ER graph after $max_retry retries.")
end


export generate_scale_free_graph
# Generate an undirected scale-free style graph according to the user's definition:
# Start with S isolated nodes, then run I iterations.
# In each iteration, add one new node and connect it to c uniformly chosen existing nodes.
# Total number of nodes = S + I
# Total number of edges = I * c
# Source = 1, sink = S + I
#
# Note:
# This is uniform attachment, not the standard preferential-attachment BA model.

function generate_scale_free_graph(S::Int, I::Int, c::Int;
                                   weight_type::Symbol = :uniform,
                                   random::Bool = true,
                                   p1::Float64 = 1.0,
                                   p2::Float64 = 5.0,
                                   require_path::Bool = false,
                                   max_retry::Int = 1000)

    if S <= 0
        error("S must be positive.")
    end

    if I <= 0
        error("I must be positive.")
    end

    if c <= 0
        error("c must be positive.")
    end

    # At the first iteration, the new node can only connect to the initial S nodes
    if c > S
        error("c must satisfy c <= S, because at the first iteration there are only S existing nodes.")
    end

    n = S + I
    s = 1
    t = n

    for _ in 1:max_retry
        g = MultiGraph(n)

        # Initial S nodes are isolated, so initially there are no edges

        for new_node in (S + 1):n
            num_existing = new_node - 1

            # Choose c distinct existing nodes uniformly at random
            chosen = randperm(num_existing)[1:c]

            for old_node in chosen
                if random
                    add_random_weight_edge!(g, new_node, old_node;
                                            weight_type = weight_type,
                                            p1 = rand(),
                                            p2 = p2)
                else
                    add_random_weight_edge!(g, new_node, old_node;
                                            weight_type = weight_type,
                                            p1 = p1,
                                            p2 = p2)
                end
            end
        end

        if !require_path || has_path(g, s, t)
            return g, s, t
        end
    end

    error("Failed to generate a scale-free graph with a path from source to sink after $max_retry retries.")
end

export generate_layered_graph_fixed_degree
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
                                             random::Bool = true,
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

    g = MultiGraph(n)

    # Store all layers
    layers = Vector{Vector{Int}}(undef, L)
    for l in 1:L
        layers[l] = get_layer_nodes(L, B, l)
    end

    # Source -> every node in first layer
    for v in layers[1]
        if random 
            add_random_weight_edge!(g, source, v;
                                weight_type=weight_type,
                                p1=rand(), p2=rand())
        else
            add_random_weight_edge!(g, source, v;
                                weight_type=weight_type,
                                p1=p1, p2=p2)
        end
    end

    # Between consecutive layers:
    # each node chooses c distinct nodes in the next layer
    for l in 1:(L - 1)
        next_layer = layers[l + 1]
        for u in layers[l]
            chosen_idx = randperm(B)[1:c]
            for idx in chosen_idx
                v = next_layer[idx]
                if random
                    add_random_weight_edge!(g, u, v;
                                            weight_type=weight_type,
                                            p1=rand(), p2=rand())
                else
                    add_random_weight_edge!(g, u, v;
                                            weight_type=weight_type,
                                            p1=p1, p2=p2)
                end
            end
        end
    end

    # Every node in last layer -> destination
    for u in layers[L]
        if random
            add_random_weight_edge!(g, u, destination;
                                weight_type=weight_type,
                                p1=rand(), p2=rand())
        else
            add_random_weight_edge!(g, u, destination;
                                weight_type=weight_type,
                                p1=p1, p2=p2)
        end
        
    end

    return g, source, destination
end



end # module Graph