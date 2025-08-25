function [Best_Score,convergence_curve]=PGOA_2(pop_size,max_iter,lb,ub,dim,fhd,varargin)
% 初始化
 Best_X=[];
 Best_Score=inf;
 groups=4;
 convergence_curve=zeros(max_iter,1);
%初始化第一个随机种群
for g = 1:groups

   for i=1:pop_size/groups
    %计算 塘鹅 的适应度值
        group(g).X=initialization(pop_size/groups,dim,ub,lb);
        group(g).Pop_Fit(i)=feval( fhd, group(g).X(i,:)', varargin{:} );
        if group(g).Pop_Fit(i)<Best_Score
            Best_Score=group(g).Pop_Fit(i);
            Best_X=group(g).X(i,:);
        end
   end
   group(g).MX=group(g).X(:,:);
end


%%主循环
for It=1:max_iter
    for g = 1:groups
           if rem(It,20) == 0       %每20代交流一次
                RH = int8(rand*pop_size/groups);
                RE = RH+int8(rand*(pop_size/groups/4));
                RH = max(1,min(pop_size/groups,RH));
                RE = max(1,min(pop_size/groups,RE));
                for r = RH:RE
                    for d = 1:dim
                        group(g).X(r,d) = Best_X(d)*(0.9+0.2*rand);    %每一组都用TotalBest取代               
                    end
                    group(g).pbest(r,:) = Best_X;
                    group(g).fitnesspbest(r) = Best_Score;
                end
                group(g).gbest = Best_X;
                group(g).fitnessgbest = Best_Score;
           end
    t=1-It/max_iter;    %eq3
    t2=1+It/max_iter;
    a=2*cos(2*pi*rand)*t;          %U eq4
    b=2*Vshape(2*pi*rand)*t;     %V eq5
    A=(2*rand-1)*a; %eq10
    B=(2*rand-1)*b; %eq11
    %%开发阶段:
    if rand>0.5   %开发
        for i=1:pop_size/groups
            if rand>=0.5    %U型潜水


                u1= unifrnd(-a,a,1,dim);
                u2=A*(group(g).X(i,:)-group(g).X(randperm(pop_size/groups,1),:));    %eq8
                group(g).MX(i,:)= group(g).X(i,:)+u1+u2;   %eq7a

            else %V型潜水
                v1= unifrnd(-b,b,1,dim);
                v2=B*( group(g).X(i,:)-mean( group(g).X));  %eq9
                group(g).MX(i,:)= group(g).X(i,:)+v1+v2;   %eq7b
            end
        end
        
        group(g).MX = boundaryCheck( group(g).MX, lb, ub); %边界检查
        %重新计算适应度
        for i=1:pop_size/groups
             group(g).New_Fit=feval(fhd,group(g).MX(i,:)',varargin{:});
            if  group(g).New_Fit< group(g).Pop_Fit(i)
                 group(g).fitness(i)= group(g).New_Fit;
                 group(g).X(i,:)= group(g).MX(i,:);
            end
            if  group(g).New_Fit< Best_Score
                 Best_Score= group(g).New_Fit;
                 Best_X= group(g).MX(i,:);
            end
        end
        
        %%抓鱼阶段:
    else
        vel=1.5;    %速度
        M=2.5;  %重量
        L=0.2 + (2-0.2) * rand();   %eq16
        r=M*vel^2/L;    %eq15
        Captureability=1/(r*t2);%eq13
        u=0.2;%0.2
        
        for i=1:pop_size/groups
            if Captureability> u    %能量够，进行捕捉
                delta=Captureability.*abs( group(g).X(i,:)- Best_X);   %eq18
                group(g).MX(i,:)=t*delta.*( group(g).X(i,:)- Best_X)+ group(g).X(i,:);    %eq17(a)
            else
                P=Levy(dim);    %能量不够，进行levy寻找
                 group(g).MX(i,:)= Best_X-( Best_X- group(g).X(i,:)).*P*t;    %eq17(b)
            end
        end
        %边界检查
         group(g).MX = boundaryCheck( group(g).MX, lb, ub);
        %重新计算适应度
        for i=1:pop_size/groups
             group(g).New_Fit=feval(fhd,group(g).MX(i,:)',varargin{:});
            if  group(g).New_Fit< group(g).Pop_Fit(i)
                 group(g).Pop_Fit(i)= group(g).New_Fit;
                 group(g).X(i,:)= group(g).MX(i,:);
            end
            if  group(g).New_Fit< Best_Score
                 Best_Score= group(g).New_Fit;
                 Best_X= group(g).MX(i,:);
            end
        end
    end 
    end
     convergence_curve(It)=Best_Score;
end
end

%% 莱维飞行
function o=Levy(d)
beta=1.5;
sigma=(gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u=randn(1,d)*sigma;
v=randn(1,d);
step=u./abs(v).^(1/beta);
o=step;
end


%% initialization
function Positions=initialization(SearchAgents_no,dim,ub,lb)

Boundary_no= size(ub,2); 
if Boundary_no==1
    Positions=rand(SearchAgents_no,dim).*(ub-lb)+lb;  
end
if Boundary_no>1
    for i=1:dim
        ub_i=ub(i);
        lb_i=lb(i);
        Positions(:,i)=rand(SearchAgents_no,1).*(ub_i-lb_i)+lb_i;  
    end
end
end

%% boundaryCheck
 %若鱼的位置在最大值和最小值之间，则位置不需要调整；若超过最大值，
 %则回到最大值边界，若超过最小值，则回到最小值边界。~表示取反
function [ X ] = boundaryCheck(X, lb, ub)

for i=1:size(X,1) %获得矩阵x行数
    FU=X(i,:)>ub;
    FL=X(i,:)<lb;
    X(i,:)=( X(i,:) .* (~(FU+FL)) ) + ub .* FU + lb .* FL;
end
end

%% 速度公式
function m=Vshape(t)
m=((-1/pi)*t+1).*(t>0 & t<pi)+((1/pi)*t-1).*(t>=pi & t<2*pi);
end
