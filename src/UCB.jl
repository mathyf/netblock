module UCB

export UCBLearner, select_arm, update!, reset!

# UCB learner structure
mutable struct UCBLearner
    K::Int                    # number of arms
    counts::Vector{Int}       # number of pulls for each arm
    values::Vector{Float64}   # estimated mean reward
    t::Int                    # total time step
    c::Float64                # exploration coefficient
    regret_history::Vector{Float64}  # history of regrets
end

# constructor
function UCBLearner(K::Int, c::Float64)
    return UCBLearner(
        K,
        zeros(Int, K),
        zeros(Float64, K),
        0,
        c,
        Float64[]
    )
end

# select arm using UCB1
function select_arm(agent::UCBLearner)
    agent.t += 1

    # force initial exploration: pull each arm once
    for a in 1:agent.K
        if agent.counts[a] == 0
            return a
        end
    end

    ucb_values = similar(agent.values)

    for a in 1:agent.K
        bonus = 2 * agent.c * sqrt(log(agent.t) / agent.counts[a])
        ucb_values[a] = agent.values[a] + bonus
    end

    return argmax(ucb_values)
end

# update with observed reward
function update!(agent::UCBLearner, arm::Int, reward::Float64, optimal_reward::Float64)
    agent.counts[arm] += 1
    n = agent.counts[arm]

    # incremental mean update
    old = agent.values[arm]
    agent.values[arm] += (reward - old) / n
    push!(agent.regret_history, optimal_reward - reward)
end



# reset the learner
function reset!(agent::UCBLearner)
    agent.counts .= 0
    agent.values .= 0.0
    agent.t = 0
    agent.regret_history = Float64[]
end



end # module