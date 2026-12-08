using Plots, Distributions

function likelihood_normal(mu, sigma, x)
    return exp(-(x - mu)^2 / (2sigma^2)) / (sigma * sqrt(2pi))
end

function plot_distribution(mu, sigma)
    # ne ducem 4 deviatii standard la stanga si la dreapta
    x = range(mu - 4sigma, mu + 4sigma, length=500)
    p = plot(x, pdf.(Normal(mu, sigma), x))
    display(p)
    savefig(p, "./output/normal.svg")
    readline()
end

function main()
    # Ex 1
    mu, sigma = 90, 10
    d = Normal(mu, sigma)
    # plot_distribution(mu, sigma)

    # Ex 2
    xt = 82
    l1 = pdf(d, xt)
    l2 = likelihood_normal(mu, sigma, xt)
    println("Val. din librarie: $l1 \nVal. calculata manual: $l2")

    # Ex 3
    x = [82, 106, 120, 68, 83, 89, 130, 92, 99, 89]
    lhs = likelihood_normal.(mu, sigma, x) 
    for (i, lh) in enumerate(lhs)
        println("x_$i = $lh")
    end

    # Ex 4
    # Parametrii modelului nostru normal (adica mu, sigma)
    # prespunem initial ca provin din 2 distributii in felul urmator:
    prior_mu = Normal(100, 50)
    prior_sigma = Uniform(1, 70)
    
    # theta = (mu, sigma)
    p_mu = pdf(prior_mu, mu)
    p_sigma = pdf(prior_sigma, sigma)
    p_theta = p_mu * p_sigma
    println("Probabilitatea a priori pt mu: $p_mu \nProbabilitatea a priori pt sigma: $p_sigma")

    # Ex 5
    total_lh = prod(lhs)
    posterior = total_lh * p_theta 
    println("Probabilitatea a posterior pentru datele noastre: $posterior")

    # Ex 6
    mu_candidates = [70, 75, 80, 85, 90, 95, 100]
    sigma_candidates = [5, 10, 15, 20]

    best_post = -Inf
    best_mu, best_sigma = -1, -1

    for mu_c in mu_candidates
        for sigma_c in sigma_candidates
            # repetam procesul de la ex de mai sus
            d = Normal(mu_c, sigma_c)
            tlh = prod(likelihood_normal.(mu_c, sigma_c, x))
            p_theta = pdf(prior_mu, mu_c) * pdf(prior_sigma, sigma_c)
            cand_post = tlh * p_theta   

            if cand_post > best_post
                best_post = cand_post
                best_mu = mu_c
                best_sigma = sigma_c
            end
        end
    end
    println("Cel mai bun model este: (mu = $best_mu, sigma = $best_sigma)")
    println("Cu prob. a posteriori: $best_post")
end

main()