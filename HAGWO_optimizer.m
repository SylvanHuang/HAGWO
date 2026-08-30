% ====================== HAGWO (改进版GWO) =========================
% 作者：基于论文 "GWTHRO" 严格实现（已修复所有公式/伪代码不一致问题）
% HAGWO: A Hierarchical Adversarial Gray Wolf Optimizer for UAV Collaborative Trajectory Planning
% 改进点：
%   1. 动态分层（前期劣狼主导探索，后期优狼主导开发）
%   2. 分级对抗更新（优狼精炼、中狼Levy扰动、劣狼对抗跳出局部最优）
%   3. 保留原始GWO精英引导（X1/X2/X3）
%   4. Levy飞行 + 动态p权重
% 使用方法：与原GWO完全一致
% [Score, Position, Conv_curve, History_pos, Avg_curve, Div_curve, Traj_dim1] = ...
%     HAGWO_optimizer(N, Max_iter, lb, ub, dim, fobj)

function [Score, Position, Conv_curve, History_pos, Avg_curve, Div_curve, Traj_dim1] = ...
    HAGWO_optimizer(N, Max_iter, lb, ub, dim, fobj)

    % 初始化种群
    X = initialization(N, dim, ub, lb);          % 你原来的初始化函数
    fitness = zeros(1, N);
    for i = 1:N
        fitness(i) = fobj(X(i, :));
    end

    % 记录历史（与原GWO输出一致）
    History_pos = zeros(N, dim, Max_iter);
    Conv_curve = zeros(1, Max_iter);
    Avg_curve = zeros(1, Max_iter);
    Div_curve = zeros(1, Max_iter);
    Traj_dim1 = zeros(1, Max_iter);

    for Iter = 1:Max_iter
        % ==================== 1. 动态分层 ====================
        [~, sort_idx] = sort(fitness, 'ascend');   % 按适应度升序排序（最小化问题）

        if Iter <= 0.5 * Max_iter
            n_superior = round(0.1 * N);   % 优狼
            n_medium   = round(0.3 * N);   % 中狼
        else
            n_superior = round(0.3 * N);
            n_medium   = round(0.3 * N);
        end
        n_inferior = N - n_superior - n_medium;

        % 保证分组合理
        n_superior = max(3, min(n_superior, N-2));   % 至少3个优狼（保证有α/β/δ）
        n_medium   = max(1, min(n_medium, N - n_superior));
        n_inferior = N - n_superior - n_medium;

        superior_idx = sort_idx(1:n_superior);
        medium_idx   = sort_idx(n_superior+1 : n_superior+n_medium);
        inferior_idx = sort_idx(n_superior+n_medium+1 : end);

        % 更新当前领导狼（α/β/δ）
        Alpha_pos = X(sort_idx(1), :);  Alpha_score = fitness(sort_idx(1));
        Beta_pos  = X(sort_idx(2), :);  Beta_score  = fitness(sort_idx(2));
        Delta_pos = X(sort_idx(3), :);  Delta_score = fitness(sort_idx(3));

        % ==================== 2. 计算动态参数 ====================
        p  = 1 - Iter / Max_iter;                    % 动态权重（早期探索→后期开发）

        % Levy飞行（Mantegna算法，标准实现，β=1.5）
        beta = 1.5;
        sigma = (gamma(1 + beta) * sin(pi * beta / 2) / ...
                (gamma((1 + beta)/2) * beta * 2^((beta-1)/2)))^(1/beta);
        levy = (randn(1, dim) * sigma) ./ (abs(randn(1, dim)).^(1/beta));   % 向量Levy
        lf = 0.1 * (1 - Iter / Max_iter) * levy;     % 动态扰动因子

        % ==================== 3. 计算原始GWO精英引导方向（X1/X2/X3）================
        % 每匹狼都先计算原始GWO的三个候选位置（与原论文公式一致）
        a = 2 - Iter * (2 / Max_iter);   % 与原GWO保持一致的a参数

        % ==================== 4. 分组更新 ====================
        % ---------- (1) 优狼组（Superior） ----------
        for k = 1:length(superior_idx)
            i = superior_idx(k);

            % 计算原始GWO的X1/X2/X3
            [X1, X2, X3] = compute_GWO_candidates(X(i,:), Alpha_pos, Beta_pos, Delta_pos, a);

            % 随机选另一匹优狼
            rand_idx = superior_idx(randi(length(superior_idx)));
            while rand_idx == i, rand_idx = superior_idx(randi(length(superior_idx))); end
            X_rand = X(rand_idx, :);

            % 公式(28)
            avg_leaders = (X1 + X2 + X3) / 3;
            X_new = p * avg_leaders + (1 - p) * X_rand;

            % 边界 + 贪婪选择
            X_new = max(min(X_new, ub), lb);
            fit_new = fobj(X_new);
            if fit_new < fitness(i)
                X(i, :) = X_new;
                fitness(i) = fit_new;
            end
        end

        % ---------- (2) 中狼组（Medium） ----------
        for k = 1:length(medium_idx)
            i = medium_idx(k);

            [X1, X2, X3] = compute_GWO_candidates(X(i,:), Alpha_pos, Beta_pos, Delta_pos, a);
            avg_leaders = (X1 + X2 + X3) / 3;

            % 随机从优狼组选两个（rand1用于主学习，rand2用于扰动）
            rand_super1 = superior_idx(randi(length(superior_idx)));
            rand_super2 = superior_idx(randi(length(superior_idx)));
            X_rand1 = X(rand_super1, :);
            X_rand2 = X(rand_super2, :);

            % 公式(30)
            temp = p * avg_leaders + (1 - p) * X_rand1;
            X_new = temp + lf .* (X(i, :) - (p * avg_leaders + (1 - p) * X_rand2));

            X_new = max(min(X_new, ub), lb);
            fit_new = fobj(X_new);
            if fit_new < fitness(i)
                X(i, :) = X_new;
                fitness(i) = fit_new;
            end
        end

        % ---------- (3) 劣狼组（Inferior） ----------
        for k = 1:length(inferior_idx)
            i = inferior_idx(k);

            [X1, X2, X3] = compute_GWO_candidates(X(i,:), Alpha_pos, Beta_pos, Delta_pos, a);
            avg_leaders = (X1 + X2 + X3) / 3;

            % 随机从中狼组选两个
            rand_med1 = medium_idx(randi(length(medium_idx)));
            rand_med2 = medium_idx(randi(length(medium_idx)));
            X_rand1 = X(rand_med1, :);
            X_rand2 = X(rand_med2, :);

            % 公式(32)
            temp = p * avg_leaders + (1 - p) * (X_rand1 + X_rand2) / 2;
            X_new = temp + lf .* (temp - X(i, :));   % 对抗跳出

            X_new = max(min(X_new, ub), lb);
            fit_new = fobj(X_new);
            if fit_new < fitness(i)
                X(i, :) = X_new;
                fitness(i) = fit_new;
            end
        end

        % ==================== 5. 更新记录 ====================
        [~, idx] = sort(fitness, 'ascend');
        Alpha_pos = X(idx(1), :);  Alpha_score = fitness(idx(1));

        History_pos(:, :, Iter) = X;
        Conv_curve(Iter) = Alpha_score;
        Avg_curve(Iter) = mean(arrayfun(@(j) fobj(X(j,:)), 1:N));
        Div_curve(Iter) = mean(sqrt(sum((X - repmat(Alpha_pos, N, 1)).^2, 2)));
        Traj_dim1(Iter) = Alpha_pos(1);
    end

    % 返回结果（与原GWO完全一致）
    Score = Alpha_score;
    Position = Alpha_pos;
end

% ====================== 辅助函数：计算原始GWO的X1/X2/X3 ======================
function [X1, X2, X3] = compute_GWO_candidates(Xi, Alpha, Beta, Delta, a)
    % 完全复用原GWO的候选位置计算逻辑
    r1 = rand(1, size(Xi,2)); r2 = rand(1, size(Xi,2));
    A1 = 2*a*r1 - a;  C1 = 2*r2;
    D_alpha = abs(C1 .* Alpha - Xi);
    X1 = Alpha - A1 .* D_alpha;

    r1 = rand(1, size(Xi,2)); r2 = rand(1, size(Xi,2));
    A2 = 2*a*r1 - a;  C2 = 2*r2;
    D_beta = abs(C2 .* Beta - Xi);
    X2 = Beta - A2 .* D_beta;

    r1 = rand(1, size(Xi,2)); r2 = rand(1, size(Xi,2));
    A3 = 2*a*r1 - a;  C3 = 2*r2;
    D_delta = abs(C3 .* Delta - Xi);
    X3 = Delta - A3 .* D_delta;
end