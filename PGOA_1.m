
function [TotalBest,convergence_curve]=PGOA_1(pop_size,max_iter,lb,ub,dim,fhd,varargin)
% initialize
TotalBest=inf;
TotalPosition=[];
%Initialize the first random population

convergence_curve=zeros(max_iter,1);

groups = 4;
sizepop = pop_size/groups;

for g = 1:groups
  group(g).X=initialization(sizepop,dim,ub,lb);
  group(g).sizepop = sizepop;
  group(g).Best_X=[];
  group(g).Best_Score=inf;
end

for g = 1:groups
    for i=1:group(g).sizepop
        group(g).Pop_Fit(i)=feval(fhd,group(g).X(i,:)',varargin{:});
        if group(g).Pop_Fit(i)<group(g).Best_Score
          group(g).Best_Score= group(g).Pop_Fit(i);
          group(g).Best_X= group(g).X(i,:);
        end
    end
    group(g).MX=group(g).X(:,:);
end

%MX is an intermediate variable that stores the evolved X value, and assigns the value to X if MX is better than X after calculation.MX=X(:,:);


%%Main loop
for It=1:max_iter
 for g = 1:groups 
      if rem(It,5) == 0
          Pbest=zeros(groups,dim);
          Pbest(1,:)=group(1).Best_X(1,:);
          Pbest(2,:)=group(2).Best_X(1,:);
          Pbest(3,:)=group(3).Best_X(1,:);
          Pbest(4,:)=group(4).Best_X(1,:);
           RH = int8(rand*sizepop);
           RE = RH+int8(rand*(sizepop/4));
           RH = max(1,min(sizepop,RH));
           RE = max(1,min(sizepop,RE));
           for r = RH:RE
              for d=1:dim
               r4=rand();
              if r4<1/5
               group(g).X(r,d) = group(g).X(r,d)+(Pbest(1,d)-group(g).X(r,d))*rand;
              end
              if 1/5<=r4<2/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d))/2-group(g).X(r,d))*rand;
              end
              if 2/5<=r4<3/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d)+Pbest(3,d))/3-group(g).X(r,d))*rand;
              end
              if 3/5<=r4<4/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d)+Pbest(3,d)+Pbest(4,d))/4-group(g).X(r,d))*rand;
              end
              if 4/5<=r4<1
               group(g).X(r,d) = group(g).X(r,d)+(TotalPosition(d)-group(g).X(r,d))*rand;
              end
             end
           end
      end  
    t=1-It/max_iter;
    t2=1+It/max_iter;
    a=2*cos(2*pi*rand)*t;          %U
    b=2*Vshape(2*pi*rand)*t;     %V
    A=(2*rand-1)*a;
    B=(2*rand-1)*b;
    %% Exploration:
    if rand>0.5
        for i=1:group(g).sizepop
            if rand>=0.5
                u1= unifrnd(-a,a,1,dim);
                u2=A*(group(g).X(i,:)-group(g).X(randperm(group(g).sizepop,1),:));
                group(g).MX(i,:)=group(g).X(i,:)+u1+u2;
            else
                v1= unifrnd(-b,b,1,dim);
                v2=B*(group(g).X(i,:)-mean(group(g).X));
                group(g).MX(i,:)=group(g).X(i,:)+v1+v2;
            end
        end
        
        group(g).MX = boundaryCheck(group(g).MX, lb, ub);
        for i=1:group(g).sizepop
            New_Fit=feval(fhd,group(g).MX(i,:)',varargin{:});
            if New_Fit<group(g).Pop_Fit(i)
                group(g).Pop_Fit(i)=New_Fit;
                group(g).X(i,:)=group(g).MX(i,:);
            end
            if New_Fit<group(g).Best_Score
                group(g).Best_Score=New_Fit;
                group(g).Best_X=group(g).MX(i,:);
            end
        end
        
        %% Exploitation:
    else
        vel=1.5;
        M=2.5;
        L=0.2 + (2-0.2) * rand();
        r=M*vel^2/L;
        Captureability=1/(r*t2);
        u=0.15;%0.2
        
        for i=1:group(g).sizepop
            if Captureability> u
                delta=Captureability.*abs(group(g).X(i,:)-group(g).Best_X);
                group(g).MX(i,:)=t*delta.*(group(g).X(i,:)-group(g).Best_X)+group(g).X(i,:);
            else
                P=Levy(dim);
                group(g).MX(i,:)=group(g).Best_X-(group(g).Best_X-group(g).X(i,:)).*P*t;
            end
        end
        
        group(g).MX = boundaryCheck(group(g).MX, lb, ub);
        for i=1:group(g).sizepop
            New_Fit=feval(fhd,group(g).MX(i,:)',varargin{:});
            if New_Fit<group(g).Pop_Fit(i)
                group(g).Pop_Fit(i)=New_Fit;
                group(g).X(i,:)=group(g).MX(i,:);
            end
            if New_Fit<group(g).Best_Score
                group(g).Best_Score=New_Fit;
                group(g).Best_X=group(g).MX(i,:);
            end
        end
    end
   if group(g).Best_Score<TotalBest
         TotalPosition=group(g).Best_X;
         TotalBest=group(g).Best_Score;
   end
 end
    convergence_curve(It)=TotalBest;
end
end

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

