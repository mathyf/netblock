include("./Graph.jl")
include("./UCB.jl")
include("./TS.jl")
using .Graph
using .UCB
using .TS
using Random
using Plots
using Statistics

K = 20
#cases = ["baseline", "arm5", "ERgraph", "arm20", "exponential", "SFgraph","arm15", "arm25","uniform","arm30"]
cases = ["baseline"]
for case_name in cases
    println("Running case: ", case_name)
    g = Vector{MultiGraph}(undef, K)
    s = Vector{Int}(undef, K)
    t = Vector{Int}(undef, K)
    actionset = Vector{Vector{Vector{Float64}}}(undef, K)
    id = Vector{Int}(undef, K)
    expected_optimal_reward = Vector{Float64}(undef, K)
    path = "./data/" * case_name* "/"
    #path = "../test/"
    for i in 1:K
        g[i], s[i], t[i] = load_graph(path * "graph$(i).txt")
        actionset[i] = load_actions(path * "actionset$(i).txt")
        id[i], expected_optimal_reward[i] = argmax_interdiction(g[i], s[i], t[i], actionset[i], 100000, false)
    end

    UCB_agent = UCBLearner(length(actionset[1]), 0.14)
    TS_agent = TSLearner(length(actionset[1]), -0.50)
    T = 100000
    N = 100
    ucb_cumsum = Vector{Vector{Float64}}()
    ts_cumsum  = Vector{Vector{Float64}}()

    UCB_time = []
    TS_time = []
    for graph_index in 1:K
        for j in 1:N
            UCB.reset!(UCB_agent)
            TS.reset!(TS_agent)
            ucb_circle = 0.0
            ts_circle = 0.0
            for i in 1:T
                realized = sample_weights(g[graph_index])

                    # Realized optimal reward under this sampled graph
                optimal_reward = shortest_path_with_interdiction(
                    g[graph_index], s[graph_index], t[graph_index], realized, actionset[graph_index][id[graph_index]]
                ).distance

                    # UCB
                
                ucb_circle += @elapsed begin
                    UCB_action_index = UCB.select_arm(UCB_agent)
                    UCB_reward = shortest_path_with_interdiction(
                        g[graph_index], s[graph_index], t[graph_index], realized, actionset[graph_index][UCB_action_index]
                    ).distance
                    UCB.update!(UCB_agent, UCB_action_index, UCB_reward, optimal_reward)
                end
                    # TS

                ts_circle += @elapsed begin
                    TS_action_index = TS.select_arm(TS_agent)
                    TS_reward = shortest_path_with_interdiction(
                        g[graph_index], s[graph_index], t[graph_index], realized, actionset[graph_index][TS_action_index]
                    ).distance
                    TS.update!(TS_agent, TS_action_index, TS_reward, optimal_reward)
                end
            end

            push!(UCB_time, ucb_circle)
            push!(TS_time, ts_circle)
            push!(ucb_cumsum, cumsum(UCB_agent.regret_history))
            push!(ts_cumsum,  cumsum(TS_agent.regret_history))
        end
    end
        

        # Convert Vector{Vector} to T x N matrix
    ucb_mat = reduce(hcat, ucb_cumsum)
    ts_mat  = reduce(hcat, ts_cumsum)

        # Mean cumulative regret across runs
    ucb_mean = vec(mean(ucb_mat, dims=2))
    ts_mean  = vec(mean(ts_mat, dims=2))

    ucb_std = vec(std(ucb_mat, dims=2))
    ts_std  = vec(std(ts_mat, dims=2))

    ucb_ci = 1.96 .* ucb_std ./ sqrt(K*N)
    ts_ci  = 1.96 .* ts_std ./ sqrt(K*N)

    println("Total for UCB: ", sum(UCB_time), " seconds, with mean cumulative regret of ", ucb_mean[end], " and standard deviation of ", ucb_std[end])
    println("Total for TS: ", sum(TS_time), " seconds, with mean cumulative regret of ", ts_mean[end], " and standard deviation of ", ts_std[end])
    plot(
        1:T,
        ucb_mean,
        ribbon = ucb_ci,
        label = "UCB Regret",
        xlabel = "Time Steps",
        ylabel = "Cumulative Regret"
    )

    p = plot!(
        1:T,
        ts_mean,
        ribbon = ts_ci,
        label = "TS Regret",
        legend = :topleft
    )

    savefig(p, "./test/" * case_name * "_long_new.pdf")
end