clear
close  all
%% 数据读取
geshu=1600;%训练集的个数
%读取数据
shuru=xlsread('input_2000.xlsx');
shuchu=xlsread('output_2000.xlsx');
% nn = randperm(size(shuru,1));%随机排序
nn=1:size(shuru,1);%正常排序
input_train =shuru(nn(1:geshu),:);
input_train=input_train';
output_train=shuchu(nn(1:geshu),:);
output_train=output_train';
input_test =shuru(nn((geshu+1):end),:);
input_test=input_test';
output_test=shuchu(nn((geshu+1):end),:); 
output_test=output_test';
%样本输入输出数据归一化
[aa,bb]=mapminmax([input_train input_test]);
[cc,dd]=mapminmax([output_train output_test]);
global inputn outputn shuru_num shuchu_num
[inputn,inputps]=mapminmax('apply',input_train,bb);
[outputn,outputps]=mapminmax('apply',output_train,dd);
shuru_num = size(input_train,1); % 输入维度
shuchu_num = 1;  % 输出维度
%%
% %data=double(xtrain');
% label=double(ytrain');  %要求数据集每一行代表一个样本 ;label每行为标签
%  
% [M,N]=size(data); % M:总样本量； N:一个样本的元素总数
% indices=crossvalind('Kfold',data(1:M,N),5);  %进行随机分包
%  
% for k=1:5  %交叉验证k=10，10个包轮流作为测试集
%     test = (indices == k);   %获得test集元素在数据集中对应的单元编号
%     train = ~test;  %train集元素的编号为非test元素的编号
%     train_data=data(train,:);%从数据集中划分出train样本的数据
%     train_label=label(train,:);
%     test_data=data(test,:);  %test样本集
%     test_label=label(test,:);
% end

% 1. 寻找最佳参数
pop_size=20;                   %初始化群体个数
dim=3;                   %初始化群体维数，
max_iter=200;                 %初始化群体最迭代次数
ub=[200 0.05 100];      %上限  % 中间层神经元个数
lb=[10 0.001 30];       %下限  % 学习率
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Q=[100 0.02 70];
X=initialization(pop_size,dim,ub,lb); %首先，初始化种群
Best_X=zeros(1,dim);
Best_Score=inf;
groups=4;
convergence_curve=zeros(max_iter,1);
%初始化第一个随机种群
for g = 1:groups

   for i=1:pop_size/groups
    %计算 塘鹅 的适应度值
        group(g).X=initialization(pop_size/groups,dim,ub,lb);
        group(g).Pop_Fit(i)=fitness(group(g).X(i,:));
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
           if rem(It,10) == 0       %每10代交流一次
                RH = int8(rand*pop_size/groups);
                RE = RH+int8(rand*(pop_size/groups/4));
                RH = max(1,min(pop_size/groups,RH));
                RE = max(1,min(pop_size/groups,RE));
                for r = RH:RE
                    for d = 1:dim
                        group(g).X(r,d) = Best_X(d)*(log(2.5)+log10(1.5)*rand); % 0.9$$log(2.5)    0.2$$log10(1.5)           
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
            if  isnan(group(g).MX(i,:))
                 group(g).MX(i,:)=Q;
            end
             New_Fit=fitness(group(g).MX(i,:));
            if  New_Fit< group(g).Pop_Fit(i)
                 group(g).fitness(i)= New_Fit;
                 group(g).X(i,:)= group(g).MX(i,:);
            end
            if  New_Fit< Best_Score
                 Best_Score= New_Fit;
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
             if  isnan(group(g).MX(i,:))
                 group(g).MX(i,:)=Q;
            end
           New_Fit=fitness(group(g).MX(i,:));
            if  New_Fit< group(g).Pop_Fit(i)
                 group(g).Pop_Fit(i)= New_Fit;
                 group(g).X(i,:)= group(g).MX(i,:);
            end
            if  New_Fit< Best_Score
                 Best_Score= New_Fit;
                 Best_X= group(g).MX(i,:);
            end
        end
    end 
    end
     convergence_curve(It)=Best_Score;
end
zhongjian1_num = round(Best_X(1));  
xue = Best_X(2);
epochs= round(Best_X(3)); 
%% 模型建立与训练
layers = [ ...
    sequenceInputLayer(shuru_num)    % 输入层
    lstmLayer(round(zhongjian1_num))        % LSTM层
    fullyConnectedLayer(shuchu_num)  % 全连接层
    regressionLayer];
 
options = trainingOptions('adam', ...   % 梯度下降
    'MaxEpochs',epochs, ...                % 最大迭代次数
    'GradientThreshold',1, ...         % 梯度阈值 
    'InitialLearnRate',xue,...
    'Verbose',0, ...
    'Plots','training-progress');            % 学习率
%% 训练LSTM
net = trainNetwork(inputn,outputn,layers,options);
%% 预测
net = resetState(net);% 网络的更新状态可能对分类产生了负面影响。重置网络状态并再次预测序列。
[~,Ytrain]= predictAndUpdateState(net,inputn);
test_simu=mapminmax('reverse',Ytrain,dd);%反归一化
rmse = sqrt(mean((test_simu-output_train).^2));   % 训练集
%测试集样本输入输出数据归一化
inputn_test=mapminmax('apply',input_test,bb);
[net,an]= predictAndUpdateState(net,inputn_test);
test_simu1=mapminmax('reverse',an,dd);%反归一化
error1=test_simu1-output_test;%测试集预测-真实
%计算均方根误差 (RMSE)。
rmse1 = sqrt(mean((test_simu1-output_test).^2));  % 测试集
%% 画图

%将预测值与测试数据进行比较。
figure
plot(output_train)
hold on
plot(test_simu,'.-','LineWidth',1)
hold off
legend(["True Value" "Predicted Value"])
xlabel("Sample")
title("Training Sets")


figure
plot(output_test)
hold on
plot(test_simu1,'.-','LineWidth',1)
hold off
legend(["True Value" "Predicted Value"])
xlabel("Sample")
title("Test Sets")


 % 真实数据，行数代表特征数，列数代表样本数output_test = output_test;
T_sim_optimized = test_simu1;  % 仿真数据

num=size(output_test,2);%统计样本总数
error=T_sim_optimized-output_test;  %计算误差
mae=sum(abs(error))/num; %计算平均绝对误差
me=sum((error))/num; %计算平均绝对误差
mse=sum(error.*error)/num;  %计算均方误差
rmse=sqrt(mse);     %计算均方误差根
% R2=r*r;
tn_sim = T_sim_optimized';
tn_test =output_test';
N = size(tn_test,1);
R2=1-sum((tn_test-tn_sim).^2)/sum((tn_test-sum(tn_test)/N).^2);
disp(' ')
disp('----------------------------------------------------------')
disp(['平均绝对误差mae为：            ',num2str(mae)])
disp(['平均误差me为：            ',num2str(me)])
disp(['均方误差根rmse为：             ',num2str(rmse)])
disp(['决定系数R²为：             ',num2str(R2)])
disp(['中间层节点数：            ',num2str(zhongjian1_num)])
disp(['学习率：             ',num2str(xue)])
disp(['训练迭代数：             ',num2str(epochs)])
%%
function o=Levy(d)
beta=1.5;
sigma=(gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u=randn(1,d)*sigma;
v=randn(1,d);
step=u./abs(v).^(1/beta);
o=step;
end

%%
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

%%
function [ X ] = boundaryCheck(X, lb, ub)

for i=1:size(X,1)
    FU=X(i,:)>ub;
    FL=X(i,:)<lb;
    X(i,:)=(X(i,:).*(~(FU+FL)))+ub.*FU+lb.*FL;
end
end

%%
function m=Vshape(t)
m=((-1/pi)*t+1).*(t>0 & t<pi)+((1/pi)*t-1).*(t>=pi & t<2*pi);
end
















