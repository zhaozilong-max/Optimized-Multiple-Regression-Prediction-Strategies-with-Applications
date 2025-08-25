function [bestX,fMin , Convergence_curve ] = Improved_SSA21(pop, M,c,d,dim,fobj  )

    P_percent = 0.2;    % The population size of producers accounts for "P_percent" percent of the total population size
    pNum = round( pop *  P_percent );    % The population size of the producers

    lb= c.*ones( 1,dim );    % Lower limit/bounds/     a vector
    ub= d.*ones( 1,dim );    % Upper limit/bounds/     a vector

    % 1. 种群初始化改进
    % 随机生成初始种群
    x = zeros(pop, dim);
    fit = zeros(pop, 1);
    for i = 1 : pop
        x(i, :) = lb + (ub - lb) .* rand(1, dim);
        fit(i) = fobj(x(i, :));
    end

    % 生成反向种群
    x_reverse = zeros(pop, dim);
    fit_reverse = zeros(pop, 1);
    for i = 1 : pop
        rand_num = rand(1, dim);
        x_reverse(i, :) = 1.* (lb + ub) - x(i, :);
        x_reverse(i, :) = Bounds(x_reverse(i, :), lb, ub); % 边界处理
        fit_reverse(i) = fobj(x_reverse(i, :));
    end

    % 合并种群
    all_x = [x; x_reverse];
    all_fit = [fit; fit_reverse];

    % 排序并选取前 pop 个最优解作为新的初始种群
    [~, sortIndex_all] = sort(all_fit);
    x = all_x(sortIndex_all(1:pop), :);
    fit = all_fit(sortIndex_all(1:pop));

    pFit = fit;
    pX = x;                            % The individual's best position corresponding to the pFit
    [ fMin, bestI ] = min( fit );      % fMin denotes the global optimum fitness value
    bestX = x( bestI, : );             % bestX denotes the global optimum position corresponding to fMin

    % Start updating the solutions.
    Convergence_curve = zeros(M, 1); % 初始化收敛曲线
    for t = 1 : M
        [ ~, sortIndex ] = sort( pFit );% Sort.
        [fmax,B]=max( pFit );
        worse= x(B,:);

        r2=rand(1);
        L = ones(1, dim); % 定义L向量
        for i = 1 : pNum
            Q = randn(1); % 生成服从标准正态分布的随机数
            if(r2 < 0.8)
                % 论文改进公式：R2 < ST
                x( sortIndex( i ), : ) = pX( sortIndex( i ), : ) * (1 + Q);
            else
                % 论文改进公式：R2 >= ST
                x( sortIndex( i ), : ) = pX( sortIndex( i ), : ) + Q * L;
            end
            x( sortIndex( i ), : ) = Bounds( x( sortIndex( i ), : ), lb, ub );
            fit( sortIndex( i ) ) = fobj( x( sortIndex( i ), : ) );
        end

        [ fMMin, bestII ] = min( fit );
        bestXX = x( bestII, : );

        for i = ( pNum + 1 ) : pop                     % Equation (4)
            A=floor(rand(1,dim)*2)*2-1;
            if( i>(pop/2))
                x( sortIndex(i ), : )=randn(1)*exp((worse-pX( sortIndex( i ), : ))/(i)^2);
            else
                x( sortIndex( i ), : )=bestXX+(abs(( pX( sortIndex( i ), : )-bestXX)))*(A'*(A*A')^(-1))*ones(1,dim);
            end
            x( sortIndex( i ), : ) = Bounds( x( sortIndex( i ), : ), lb, ub );
            fit( sortIndex( i ) ) = fobj( x( sortIndex( i ), : ) );
        end

        c=randperm(numel(sortIndex));
        b=sortIndex(c(1:round(pop*0.2)));
        % 2. 步长因子调整改进
        fitness_best = min(pFit);
        fitness_worst = max(pFit);
        beta = fitness_best - (fitness_best - fitness_worst) * ((M - t) / M)^1.5;
        K = (pFit(sortIndex(b)) - fitness_worst) .* exp(-20 * tan((t / M)^2)) .* (2 * rand(1) - 1);

        for j =  1  : length(b)      % Equation (5)
            if( pFit( sortIndex( b(j) ) ) > fMin )
                % 3. 侦查预警麻雀位置更新改进
                levy_step = Levy(dim);
                x( sortIndex( b(j) ), : ) = levy_step .* bestX + beta * abs(x( sortIndex( b(j) ), : ) - levy_step .* bestX);
            else
                x( sortIndex( b(j) ), : ) = bestX + K(j) * ((x( sortIndex( b(j) ), : ) - worse) / (abs(pFit( sortIndex( b(j) ) ) - fmax) + exp(1)));
            end
            x( sortIndex(b(j) ), : ) = Bounds( x( sortIndex(b(j) ), : ), lb, ub );
            fit( sortIndex( b(j) ) ) = fobj( x( sortIndex( b(j) ), : ) );
        end

        for i = 1 : pop
            if ( fit( i ) < pFit( i ) )
                pFit( i ) = fit( i );
                pX( i, : ) = x( i, : );
            end

            if( pFit( i ) < fMin )
                fMin= pFit( i );
                bestX = pX( i, : );
            end
        end

        Convergence_curve(t)=fMin;
    end

    % Application of simple limits/bounds
    function s = Bounds( s, Lb, Ub)
        % Apply the lower bound vector
        temp = s;
        I = temp < Lb;
        temp(I) = Lb(I);

        % Apply the upper bound vector
        J = temp > Ub;
        temp(J) = Ub(J);
        % Update this new move
        s = temp;
    end

    % Levy 飞行函数
   function result = Levy(dim)
    if t<0.3*M
        theta=1.9;
    elseif t<0.7*M
        theta=1.5;
    else
        theta=1.1;
    end
    sigma = (gamma(1 + theta) * sin(pi * theta / 2) / (gamma((1 + theta) / 2) *  theta * 2^(( theta - 1) / 2)))^(1 / theta);
    u = randn(1, dim) * sigma;
    v = randn(1, dim);
    step = u./ (abs(v).^(1 / theta));
    result = step;
   end
end