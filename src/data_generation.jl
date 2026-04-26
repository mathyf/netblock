include("./Graph.jl")
using .Graph
using Random

Random.seed!(4321)

for i in 1:20
    # g, s, t = Graph.generate_layered_graph_fixed_degree(3, 6, 5, weight_type=:exponential, random=true, p1=1.0)
    g, s, t = Graph.generate_er_graph(20, 0.375, weight_type=:bernoulli, random=true, p1=1.0)
    # g, s, t = Graph.generate_scale_free_graph(10, 10, 7, weight_type=:bernoulli, random=true, p1=1.0)


    budget = 10.0
    cost_vector = generate_cost_vector(g, budget)
    actionset = strong_action_set(g, s, t, 100, cost_vector, budget, 10)

    #path = "./test/"
    path = "./data/ERgraph/"

    save_graph(g, s, t, path * "graph$(i).txt")
    save_actions(actionset, path * "actionset$(i).txt")
end
