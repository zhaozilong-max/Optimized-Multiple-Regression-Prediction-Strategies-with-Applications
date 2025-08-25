function [best_solution, best_fitness, convergence_curve] = GA(SearchAgents, MaxGen, lb, ub, dim, fobj)
% GA 遗传算法用于函数优化
% SearchAgents: 种群规模，MaxGen: 最大迭代次数
% lb, ub: 下上界，dim: 维度，fobj: 目标函数句柄

%% 修正维度（强制列转行）
lb = lb(:)';
ub = ub(:)';

%% 参数
Pc = 0.9;  % 交叉概率
Pm = 0.1;  % 变异概率
pop_size = SearchAgents;

% 边界展开（如 lb=0, ub=1 情况）
if numel(lb) == 1, lb = repmat(lb, 1, dim); end
if numel(ub) == 1, ub = repmat(ub, 1, dim); end

%% 初始种群
pop = repmat(lb, pop_size, 1) + rand(pop_size, dim) .* repmat((ub - lb), pop_size, 1);
fitness = zeros(pop_size, 1);
for i = 1:pop_size
    fitness(i) = fobj(pop(i, :));
end

[best_fitness, best_idx] = min(fitness);
best_solution = pop(best_idx, :);
convergence_curve = zeros(MaxGen, 1);

%% 迭代
for gen = 1:MaxGen
    % ---- 选择（改进的轮盘赌） ----
    fit_shift = fitness - min(fitness);     % 所有值非负
    prob = max(1e-10, 1 ./ (fit_shift + eps)); % 避免除0
    prob = prob / sum(prob);                % 归一化
    idx = randsample(1:pop_size, pop_size, true, prob);
    pop_sel = pop(idx, :);

    % ---- 交叉（单点交叉） ----
    for i = 1:2:pop_size-1
        if rand < Pc
            cp = randi([1, dim-1]);
            temp = pop_sel(i, 1:cp);
            pop_sel(i, 1:cp) = pop_sel(i+1, 1:cp);
            pop_sel(i+1, 1:cp) = temp;
        end
    end

    % ---- 变异 ----
    for i = 1:pop_size
        for d = 1:dim
            if rand < Pm
                pop_sel(i, d) = lb(d) + rand * (ub(d) - lb(d));
            end
        end
    end

    % ---- 更新适应度 ----
    for i = 1:pop_size
        fitness(i) = fobj(pop_sel(i, :));
    end

    % ---- 更新全局最优 ----
    [cur_best, cur_idx] = min(fitness);
    if cur_best < best_fitness
        best_fitness = cur_best;
        best_solution = pop_sel(cur_idx, :);
    end

    pop = pop_sel;
    convergence_curve(gen) = best_fitness;
end
end
