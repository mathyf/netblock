module TS

export TSLearner, select_arm, update!, reset!
using Distributions
# TS learner structure
mutable struct TSLearner
    K::Int                    # number of arms
    counts::Vector{Int}       # number of pulls for each arm
    values::Vector{Float64}   # estimated mean reward
    prior::String              # actually here it's posterior
    regret_history::Vector{Float64}  # history of regrets
    c::Float64                # exploration coefficient
end

# constructor
function TSLearner(K::Int, c::Float64)
    return TSLearner(
        K,
        zeros(Int, K),
        zeros(Float64, K),
        "normal",
        Float64[],
        c
    )
end

# select arm using TS
function select_arm(agent::TSLearner)

    # force initial exploration: pull each arm once
    # for a in 1:agent.K
    #     if agent.counts[a] == 0
    #         return a
    #     end
    # end
    sampled_values = zeros(Float64, agent.K)
    for a in 1:agent.K
        if agent.prior == "normal"
            if agent.counts[a] == 0
                return a
                #normal = rand(Normal(1000000000, 1))  # sample from prior
            else
                normal = rand(Normal(agent.values[a], agent.c / sqrt(agent.counts[a])))  # sample from posterior
            end
        end
        if agent.prior == "uniform"
            if agent.counts[a] == 0
                normal = rand(Uniform(0, 100000000))  # sample from prior
            else
                normal = rand(Uniform(max(0, agent.values[a] - 1 / sqrt(agent.counts[a])), min(100000000, agent.values[a] + 1 / sqrt(agent.counts[a]))))  # sample from posterior
            end
        end
        if agent.prior == "bernoulli"
            if agent.counts[a] == 0
                normal = rand(Bernoulli(0.5))  # sample from prior
            else
                normal = rand(Bernoulli(agent.values[a]))  # sample from posterior
            end
        end
        if agent.prior == "exponential" || agent.prior == "exp"
            if agent.counts[a] == 0
                normal = rand(Exponential(1/10000000))  # sample from prior
            else
                normal = rand(Exponential(1 / (agent.values[a] + 1e-6)))  # sample from posterior
            end
        end
        sampled_values[a] = normal
    end

    return argmax(sampled_values)
end

# update with observed reward
function update!(agent::TSLearner, arm::Int, reward::Float64, optimal_reward::Float64)
    agent.counts[arm] += 1
    n = agent.counts[arm]

    # incremental mean update
    old = agent.values[arm]
    agent.values[arm] += (reward - old) / n
    push!(agent.regret_history, optimal_reward - reward)
end


# reset the learner
function reset!(agent::TSLearner)
    agent.counts .= 0
    agent.values .= 0.0
    agent.regret_history = Float64[]
    #agent.t = 0
end



end # module