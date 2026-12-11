classdef BOMR
%BOMR Bivariate occurrence-magnitude regression for paired count outcomes.
%   MODEL = BOMR(DATA) fits BOMR-1 with NB2 margins and fixed Tau=1.
%   MODEL = BOMR(DATA, 'K', 2, 'Thresholds', 2, 'EstimateTau', true)
%   fits a higher-order model and estimates tau by maximum likelihood.
%
%   DATA.Y is an n-by-2 matrix of nonnegative integer counts. Optional
%   DATA.X, DATA.W and DATA.Z contain predictors for means, dispersions
%   and association. Include intercept columns yourself. Omitted designs
%   default to a column of ones; supplied designs are used unchanged.
%
%   MODEL.Fit.BOMR contains estimates, covariance matrices and diagnostics.
%   MODEL.predict(NEWDATA) returns marginal and joint distribution summaries.
%   MODEL.score(TESTDATA) returns joint log scores; TESTDATA must include Y.
%
%   Static methods: simulate, evaluate, event, conditional, selectK,
%   predictorFromTheta. Instance methods: predict, score, profileTau.
%   See BOMR_GUIDE.md for input shapes, options, examples and interpretation.
%   See also EXAMPLE_BOMR, RUN_EMPIRICAL.

    properties (SetAccess=private)
        Data
        Fit
    end
    properties (Constant)
        Implementation='BOMR-paper-1.0'
        PaperSHA256='ff3aeac8fbdead3222dcfeedc3d90d1d69107c58930f08563ef0840a4c0bd6d8'
    end
    methods
        function obj=BOMR(data,varargin)
            %BOMR Estimate the model by maximum likelihood.
            % Use name/value options such as K, Thresholds, EstimateTau,
            % NumStarts and ComputeInference. Full options: BOMR_GUIDE.md.
            % Fit.BOMR holds the full fit; Fit.Comparison summarizes fits.
            cfg=BOMR.options([],varargin{:}); d=BOMR.data(data,true,[]);
            if exist('fminunc','file')~=2
                error('BOMR:Dependency','Fitting requires Optimization Toolbox (fminunc).');
            end
            obj.Data=d; models={cfg.Model};
            if cfg.FitRestrictions, models={'Independent','Occurrence','BOMR'}; end
            fits=struct; initial=BOMR.initial(d,cfg);
            for j=1:numel(models)
                local=cfg; local.Model=models{j};
                if ~strcmp(local.Model,'BOMR'), local.EstimateTau=false; end
                p=initial;
                if j>1, p=fits.(models{j-1}).Parameters; p.Specification=BOMR.spec(local); end
                if ~isempty(cfg.InitialParameters) && strcmp(local.Model,cfg.Model)
                    p=cfg.InitialParameters;
                end
                p.Tau=cfg.Tau;
                if ~isempty(cfg.InitialParameters) && strcmp(local.Model,cfg.Model) && isfield(cfg.InitialParameters,'Tau')
                    p.Tau=cfg.InitialParameters.Tau;
                end
                fits.(local.Model)=BOMR.fitOne(d,local,p);
            end
            fits.Options=cfg; fits.Implementation=BOMR.Implementation;
            fits.Comparison=BOMR.comparison(fits,models,size(d.Y,1));
            if cfg.FitRestrictions
                fits.IndependenceTest=BOMR.restrictionTest(fits.BOMR,fits.Independent,d,cfg,'Independent');
                fits.PositiveFeatureTest=BOMR.restrictionTest(fits.BOMR,fits.Occurrence,d,cfg,'Occurrence');
            end
            obj.Fit=fits;
        end

        function out=predict(obj,data)
            %PREDICT Evaluate fitted distributions at supplied predictor rows.
            % OUT = MODEL.predict() uses the training data.
            % OUT.BOMR includes Mu, Variance, PZero, CountCorrelation,
            % JointZeroProbability and JointPositiveProbability.
            % Without Y, LogPMF and MeanLogScore are NaN.
            if nargin<2 || isempty(data), d=obj.Data; else, d=BOMR.data(data,false,obj.Data); end
            names=cellstr(obj.Fit.Comparison.Model); out=struct;
            for j=1:numel(names)
                f=obj.Fit.(names{j}); cfg=obj.Fit.Options; cfg.Model=names{j};
                cfg.EstimateTau=false; cfg.Tau=f.Parameters.Tau;
                out.(names{j})=BOMR.distribution(d,f.Parameters,cfg);
            end
        end

        function out=score(obj,data)
            %SCORE Joint log probabilities for observed response pairs.
            % DATA must contain Y and the same predictor columns as training.
            % OUT.BOMR provides PerObservation, Total, Mean and N.
            % Higher held-out mean scores indicate better predictive fit.
            d=BOMR.data(data,false,obj.Data);
            if ~d.HasResponse, error('BOMR:Data','Scoring requires Y.'); end
            predictions=obj.predict(d); out=struct; names=fieldnames(predictions);
            for j=1:numel(names)
                lp=predictions.(names{j}).LogPMF;
                out.(names{j})=struct('PerObservation',lp,'Total',sum(lp),'Mean',mean(lp),'N',numel(lp));
            end
        end

        function out=profileTau(obj,grid,varargin)
            %PROFILETAU Refit nuisance coefficients at fixed positive tau values.
            % GRID must contain at least three distinct values. ReferenceTau
            % defaults to 1 and is added to the grid automatically.
            % RegularReference=false gives a descriptive likelihood profile.
            % See the guide for identification and reference-test limitations.
            opt=struct('ReferenceTau',1,'RegularReference',false,'Alpha',.05);
            opt=BOMR.namedOptions(opt,varargin{:});
            BOMR.positiveScalar(opt.ReferenceTau,'ReferenceTau');
            BOMR.logicalScalar(opt.RegularReference,'RegularReference');
            if ~isnumeric(opt.Alpha)||~isscalar(opt.Alpha)||~isreal(opt.Alpha)||~isfinite(opt.Alpha)||opt.Alpha<=0||opt.Alpha>=1
                error('BOMR:Options','Alpha must be in (0,1).');
            end
            if ~isnumeric(grid)||~isreal(grid)||~isvector(grid)||numel(unique(grid))<3||any(~isfinite(grid)|grid<=0)
                error('BOMR:Options','Supply at least three distinct finite positive tau values.');
            end
            cfg=obj.Fit.Options;
            if ~strcmp(cfg.Model,'BOMR')
                error('BOMR:TauIdentification','Tau is not identified in Independent or Occurrence.');
            end
            grid=unique([grid(:);opt.ReferenceTau]); cfg.FitRestrictions=false;
            cfg.EstimateTau=false; cfg.ComputeInference=false;
            base=obj.Fit.BOMR.Parameters; records=cell(numel(grid),1);
            ll=nan(size(grid)); ok=false(size(grid)); messages=strings(size(grid));
            for j=1:numel(grid)
                try
                    cfg.Tau=grid(j); p=base; p.Tau=grid(j); p.Specification=BOMR.spec(cfg);
                    f=BOMR.fitOne(obj.Data,cfg,p); records{j}=f;
                    ll(j)=f.LogLikelihood; ok(j)=f.Converged;
                catch ex
                    messages(j)=string(ex.identifier)+": "+string(ex.message);
                end
            end
            adaptive=[]; adaptiveError=""; lr=nan(size(grid));
            if any(ok)
                good=find(ok); [best,j]=max(ll(ok)); ix=good(j);
                try
                    cfg.Tau=grid(ix); cfg.EstimateTau=true; cfg.ComputeInference=true;
                    adaptive=BOMR.fitOne(obj.Data,cfg,records{ix}.Parameters);
                    if adaptive.Converged, best=max(best,adaptive.LogLikelihood); end
                catch ex
                    adaptiveError=string(ex.identifier)+": "+string(ex.message);
                end
                lr(ok)=2*(best-ll(ok));
            end
            cut=2*gammaincinv(1-opt.Alpha,.5); support=ok & lr<=cut;
            enclosed=all(ok)&&any(support)&&~support(1)&&~support(end);
            ref=find(grid==opt.ReferenceTau,1); pvalue=NaN; reason='Descriptive profile; regular reference not requested.';
            regular=false;
            if opt.RegularReference
                regular=isempty(obj.Data.Cluster)&&all(ok)&&enclosed&&~isempty(adaptive)&& ...
                    adaptive.Diagnostics.InferenceReliable&&adaptive.Converged&& ...
                    adaptive.LogLikelihood>=max(ll(ok))-1e-5;
                if regular
                    pvalue=gammainc(lr(ref)/2,.5,'upper');
                    reason='Conditional chi-square(1) approximation: assumes identifiable interior tau, correct model and independent rows. Not bootstrap-calibrated.';
                else
                    reason='Reference withheld: clusters, failed refits, unenclosed support, or unreliable adaptive information.';
                end
            end
            out=struct('Profile',table(grid,ll,ok,lr,support,messages,'VariableNames', ...
                {'Tau','LogLikelihood','Converged','LRDrop','InRegularReferenceSupport','Error'}), ...
                'Fits',{records},'AdaptiveFit',adaptive,'AdaptiveError',adaptiveError, ...
                'ReferenceTau',opt.ReferenceTau,'ReferenceLR',lr(ref),'ReferencePValue',pvalue, ...
                'RegularReferenceAvailable',regular,'SupportEnclosed',enclosed, ...
                'Cutoff',cut,'Options',opt,'Note',reason, ...
                'Limitation','A finite grid is not an exact confidence interval. Tau is unidentified under independence/occurrence-only; weak-identification calibration is not implemented.');
        end
    end

    methods (Static)
        function out=evaluate(data,parameters,varargin)
            %EVALUATE Distribution summaries from a parameter struct, without fitting.
            % PARAMETERS normally comes from MODEL.Fit.BOMR.Parameters.
            % DATA may omit Y for prediction. Options describe the model
            % when PARAMETERS does not already contain Specification.
            cfg=BOMR.options(parameters,varargin{:}); d=BOMR.data(data,false,[]);
            p=BOMR.checkedParameters(parameters,d,cfg);
            out=BOMR.distribution(d,p,cfg);
        end

        function [Y,info]=simulate(data,parameters,varargin)
            %SIMULATE Draw paired counts from the specified BOMR model.
            % [Y,INFO] = BOMR.simulate(DATA,PARAMETERS,'Seed',123) returns
            % n-by-2 counts and rejection-sampler diagnostics. DATA needs
            % predictor rows but not Y. Supply Beta, Delta, Gamma and Tau.
            % Sampling uses infinite support, without count truncation.
            cfg=BOMR.options(parameters,varargin{:}); d=BOMR.data(data,false,[]);
            p=BOMR.checkedParameters(parameters,d,cfg); c=BOMR.components(d,p,cfg);
            if exist('poissrnd','file')~=2
                error('BOMR:Dependency','Simulation requires Statistics Toolbox (poissrnd).');
            end
            if ~isempty(cfg.Seed)
                previous=rng; guard=onCleanup(@()rng(previous));
                rng(cfg.Seed,'twister');
            end
            n=size(d.X,1); Y=zeros(n,2); Y(:,1)=BOMR.draw(c.Margins{1});
            a=BOMR.features(c.Basis{1},Y(:,1),true);
            envelope=-inf(n,1);
            for j=1:cfg.K+2
                r=reshape(c.Basis{2}.Vertices(:,j,:),n,cfg.K+1);
                envelope=max(envelope,1+BOMR.bilinear(a,r,c.ScaledTheta));
            end
            if any(envelope<1-1e-10|~isfinite(envelope))
                error('BOMR:Numerics','Invalid rejection envelope.');
            end
            pending=(1:n)'; rounds=0; proposals=0;
            while ~isempty(pending)
                rounds=rounds+1;
                if rounds>cfg.MaxRejectionRounds
                    error('BOMR:Sampling','Rejection sampler exceeded its declared round limit; no partial sample returned.');
                end
                m=BOMR.subMargin(c.Margins{2},pending); yy=BOMR.draw(m);
                b=BOMR.subBasis(c.Basis{2},pending);
                h=BOMR.features(b,yy,true);
                factor=1+BOMR.bilinear(a(pending,:),h,c.ScaledTheta(pending,:));
                if any(factor<=0|factor>envelope(pending)+1e-10)
                    error('BOMR:Admissibility','Sampler encountered an invalid interaction/envelope.');
                end
                accept=rand(numel(pending),1).*envelope(pending)<=factor;
                Y(pending(accept),2)=yy(accept); proposals=proposals+numel(pending);
                pending=pending(~accept);
            end
            info=struct('Proposals',proposals,'Rounds',rounds,'AcceptanceFraction',n/proposals, ...
                'Method','Exact conditional rejection, no support truncation','IndependentRows',true);
        end

        function out=conditional(data,parameters,given,varargin)
            %CONDITIONAL Means and probabilities conditional on the other response.
            % GIVEN is a two-element row or n-by-2 nonnegative integer matrix.
            % Column 1 fixes Y1; column 2 fixes Y2. Output column 1 describes
            % Y1|Y2=GIVEN(:,2), and column 2 describes Y2|Y1=GIVEN(:,1).
            % EventLower/EventUpper specify inclusive intervals for Y1,Y2.
            cfg=BOMR.options(parameters,varargin{:}); d=BOMR.data(data,false,[]);
            p=BOMR.checkedParameters(parameters,d,cfg); c=BOMR.components(d,p,cfg);
            n=size(d.X,1); given=BOMR.bounds(given,n,'given',false);
            a1=BOMR.features(c.Basis{1},given(:,1),true);
            a2=BOMR.features(c.Basis{2},given(:,2),true);
            means=[c.Mu(:,1)+BOMR.bilinear(c.Basis{1}.CountMoment,a2,c.ScaledTheta), ...
                c.Mu(:,2)+BOMR.bilinear(a1,c.Basis{2}.CountMoment,c.ScaledTheta)];
            z1=zeros(n,cfg.K+1); z1(:,1)=c.PPositive(:,1);
            z2=zeros(n,cfg.K+1); z2(:,1)=c.PPositive(:,2);
            zero=[c.PZero(:,1).*(1+BOMR.bilinear(z1,a2,c.ScaledTheta)), ...
                c.PZero(:,2).*(1+BOMR.bilinear(a1,z2,c.ScaledTheta))];
            lo=BOMR.bounds(cfg.EventLower,n,'EventLower',false);
            hi=BOMR.bounds(cfg.EventUpper,n,'EventUpper',true);
            if any(hi<lo,'all'), error('BOMR:Data','EventUpper must be >= EventLower.'); end
            [mass1,e1]=BOMR.intervalFeatures(c.Basis{1},lo(:,1),hi(:,1));
            [mass2,e2]=BOMR.intervalFeatures(c.Basis{2},lo(:,2),hi(:,2));
            prob=[mass1+BOMR.bilinear(e1,a2,c.ScaledTheta), ...
                mass2+BOMR.bilinear(a1,e2,c.ScaledTheta)];
            if any(means< -1e-10|~isfinite(means),'all')||any(zero< -1e-10|zero>1+1e-10,'all')||any(prob< -1e-10|prob>1+1e-10,'all')
                error('BOMR:Numerics','Invalid conditional summary.');
            end
            out=struct('Given',given,'Mean',means,'PZero',zero,'EventProbability',prob, ...
                'EventLower',lo,'EventUpper',hi,'MarginalMean',c.Mu, ...
                'Direction','Column 1: Y1|Y2=given(:,2); column 2: Y2|Y1=given(:,1).');
        end

        function out=event(data,parameters,lower,upper,varargin)
            %EVENT Probability of an inclusive rectangle of paired counts.
            % P = BOMR.event(DATA,PARAMETERS,[1 1],[Inf Inf]) gives
            % P(Y1>=1,Y2>=1) for each row. Bounds are two-element rows or
            % n-by-2 matrices; lower bounds are finite and Inf is allowed above.
            cfg=BOMR.options(parameters,varargin{:}); d=BOMR.data(data,false,[]);
            p=BOMR.checkedParameters(parameters,d,cfg); c=BOMR.components(d,p,cfg);
            n=size(d.X,1); lo=BOMR.bounds(lower,n,'lower',false); hi=BOMR.bounds(upper,n,'upper',true);
            if any(hi<lo,'all'), error('BOMR:Data','upper must be >= lower.'); end
            [f1,a1]=BOMR.intervalFeatures(c.Basis{1},lo(:,1),hi(:,1));
            [f2,a2]=BOMR.intervalFeatures(c.Basis{2},lo(:,2),hi(:,2));
            out=f1.*f2+BOMR.bilinear(a1,a2,c.ScaledTheta);
            if any(out< -1e-10|out>1+1e-10|~isfinite(out))
                error('BOMR:Numerics','Invalid rectangle probability.');
            end
        end

        function eta=predictorFromTheta(data,parameters,theta,varargin)
            %PREDICTORFROMTHETA Invert the dependence link at each predictor row.
            % THETA is n-by-(K+1)^2 in column-major order; for one row it may
            % be a (K+1)-by-(K+1) matrix. It must be strictly admissible.
            % ETA contains pointwise association predictors, not fitted Gamma.
            cfg=BOMR.options(parameters,varargin{:}); d=BOMR.data(data,false,[]);
            p=BOMR.checkedParameters(parameters,d,cfg); p.Gamma(:)=0;
            c=BOMR.components(d,p,cfg); n=size(d.X,1); L=cfg.K+1;
            if n==1&&isequal(size(theta),[L,L]), theta=theta(:)'; end
            if ~isnumeric(theta)||~isreal(theta)||~isequal(size(theta),[n,L^2])||any(~isfinite(theta),'all')
                error('BOMR:Parameters','Theta must be a finite matrix or vec-row array of the documented dimensions.');
            end
            scales=kron([1,repmat(exp(-p.Tau),1,cfg.K)],[1,repmat(exp(-p.Tau),1,cfg.K)]);
            scaled=theta.*scales;
            corners=1+BOMR.cornerPredictors(c.Basis{1}.Vertices,c.Basis{2}.Vertices,scaled);
            if any(corners<=0,'all'), error('BOMR:Admissibility','Inverse requires strict vertex interior.'); end
            lo=zeros(n,1); hi=ones(n,1);
            for j=1:1024
                grow=BOMR.lse(-hi.*corners)>-1;
                if ~any(grow), break; end
                hi(grow)=2*hi(grow);
                if any(~isfinite(hi)), error('BOMR:Numerics','Inverse-link bracket overflow.'); end
            end
            for j=1:90
                mid=(lo+hi)/2; above=BOMR.lse(-mid.*corners)>-1;
                lo(above)=mid(above); hi(~above)=mid(~above);
            end
            eta=((lo+hi)/2).*scaled/(1+log((cfg.K+2)^2));
        end

        function out=selectK(data,orders,thresholds,varargin)
            %SELECTK Fit candidate orders and select the lowest converged BIC.
            % OUT = BOMR.selectK(DATA,[1 2 3],[2 4],...) uses prefixes of
            % a common threshold sequence. OUT contains Comparison, Models
            % and SelectedK. Different orders are generally nonnested;
            % this method does not perform an across-order LR test.
            if ~isnumeric(orders)||~isreal(orders)||~isvector(orders)||isempty(orders)||any(~isfinite(orders)|orders<1|fix(orders)~=orders)||numel(unique(orders))~=numel(orders)
                error('BOMR:Options','orders must be distinct positive integers.');
            end
            base=BOMR.options([],varargin{:});
            if ~strcmp(base.Model,'BOMR')||~isempty(base.InitialParameters)
                error('BOMR:Options','selectK fits BOMR only and does not accept one shared InitialParameters matrix.');
            end
            full=BOMR.thresholds(thresholds,max(orders));
            models=cell(numel(orders),1); errors=strings(numel(orders),1); ll=nan(numel(orders),1); bic=ll; aic=ll; np=ll; conv=false(size(ll)); reliable=conv;
            for j=1:numel(orders)
                cfg=base; cfg.K=orders(j); cfg.Thresholds={full{1}(1:orders(j)-1),full{2}(1:orders(j)-1)};
                args=BOMR.optionArguments(cfg);
                try
                    m=BOMR(data,args{:}); models{j}=m; f=m.Fit.BOMR;
                    ll(j)=f.LogLikelihood; bic(j)=f.BIC; aic(j)=f.AIC; np(j)=f.NumParameters;
                    conv(j)=f.Converged; reliable(j)=f.Diagnostics.InferenceReliable;
                catch ex
                    errors(j)=string(ex.identifier)+": "+string(ex.message);
                end
            end
            eligible=conv&isfinite(bic); selected=NaN;
            if any(eligible), ix=find(eligible); [~,j]=min(bic(eligible)); selected=orders(ix(j)); end
            out=struct('Comparison',table(orders(:),ll,np,aic,bic,conv,reliable,errors,'VariableNames', ...
                {'K','LogLikelihood','NumParameters','AIC','BIC','Converged','InferenceReliable','Error'}), ...
                'Models',{models},'SelectedK',selected,'ThresholdSequence',{full}, ...
                'AcrossKLRTestAvailable',false, ...
                'Note','K-specific regressions are generally nonnested. BIC is conditional on fixed thresholds; clustered-data BIC is a working row-likelihood summary.');
        end
    end

    methods (Static, Access=private)
        function cfg=options(p,varargin)
            cfg=struct('K',1,'Thresholds',[],'MarginFamily',{{'NB2','NB2'}}, ...
                'VariancePower',[2,2],'Tau',1,'EstimateTau',false,'Model','BOMR', ...
                'FitRestrictions',false,'ComputeInference',true,'InitialParameters',[], ...
                'NumStarts',3,'MaxIterations',500,'MaxFunctionEvaluations',50000, ...
                'OptimalityTolerance',2e-6,'StepTolerance',1e-8,'FunctionTolerance',1e-9, ...
                'ScoreTolerance',2e-4,'BasisTolerance',1e-11,'Display','off', ...
                'Seed',[],'MaxRejectionRounds',100000,'EventLower',[0,0],'EventUpper',[0,0]);
            if ~isempty(p)
                if ~isstruct(p)||~isscalar(p), error('BOMR:Parameters','Parameters must be a scalar struct.'); end
                if isfield(p,'Specification')
                    spec=p.Specification; fields=fieldnames(spec);
                    for j=1:numel(fields)
                        if ~isfield(cfg,fields{j}), error('BOMR:Parameters','Unknown saved specification field.'); end
                        cfg.(fields{j})=spec.(fields{j});
                    end
                end
                if isfield(p,'Tau'), cfg.Tau=p.Tau; end
            end
            cfg=BOMR.namedOptions(cfg,varargin{:});
            BOMR.positiveInteger(cfg.K,'K');
            cfg.K=double(cfg.K);
            cfg.Thresholds=BOMR.thresholds(cfg.Thresholds,cfg.K);
            fam=lower(string(cfg.MarginFamily));
            if isscalar(fam), fam=repmat(fam,1,2); end
            if numel(fam)~=2||any(~ismember(fam,["nb1","nb2","nbp","poisson"]))
                error('BOMR:Options','MarginFamily requires Poisson, NB1, NB2 or NBP for each margin.');
            end
            fam=reshape(fam,1,2); fam(fam=="nb1")="NB1"; fam(fam=="nb2")="NB2";
            fam(fam=="nbp")="NBP"; fam(fam=="poisson")="Poisson"; cfg.MarginFamily=fam;
            nu=cfg.VariancePower;
            if isscalar(nu), nu=[nu,nu]; end
            if ~isnumeric(nu)||~isreal(nu)||numel(nu)~=2||any(~isfinite(nu))
                error('BOMR:Options','VariancePower must contain one or two finite fixed powers.');
            end
            nu=reshape(nu,1,2); nu(fam=="NB1")=1; nu(fam=="NB2")=2; nu(fam=="Poisson")=0; cfg.VariancePower=nu;
            BOMR.positiveScalar(cfg.Tau,'Tau');
            for nm={'EstimateTau','FitRestrictions','ComputeInference'}, BOMR.logicalScalar(cfg.(nm{1}),nm{1}); end
            for nm={'NumStarts','MaxIterations','MaxFunctionEvaluations','MaxRejectionRounds'}, BOMR.positiveInteger(cfg.(nm{1}),nm{1}); end
            for nm={'OptimalityTolerance','StepTolerance','FunctionTolerance','ScoreTolerance','BasisTolerance'}, BOMR.positiveScalar(cfg.(nm{1}),nm{1}); end
            if cfg.BasisTolerance>=1, error('BOMR:Options','BasisTolerance must be below one.'); end
            ix=find(strcmpi(string(cfg.Model),{'Independent','Occurrence','BOMR'}));
            if numel(ix)~=1, error('BOMR:Options','Model must be Independent, Occurrence or BOMR.'); end
            models={'Independent','Occurrence','BOMR'}; cfg.Model=models{ix};
            if cfg.EstimateTau&&~strcmp(cfg.Model,'BOMR'), error('BOMR:TauIdentification','Only BOMR can estimate tau.'); end
            if cfg.FitRestrictions&&~strcmp(cfg.Model,'BOMR'), error('BOMR:Options','FitRestrictions requires Model=BOMR.'); end
            if ~ismember(string(cfg.Display),["off","iter","final"]), error('BOMR:Options','Unsupported Display setting.'); end
            if ~isempty(cfg.Seed)&&(~isnumeric(cfg.Seed)||~isscalar(cfg.Seed)||~isreal(cfg.Seed)||~isfinite(cfg.Seed)||cfg.Seed<0||cfg.Seed>2^32-1||fix(cfg.Seed)~=cfg.Seed)
                error('BOMR:Options','Seed must be an integer in [0,2^32-1].');
            end
            if ~isempty(p)&&isfield(p,'Tau')&&~isequal(cfg.Tau,p.Tau)
                error('BOMR:Parameters','Conflicting Tau option and parameters.Tau. Change the parameter explicitly.');
            end
        end

        function out=namedOptions(out,varargin)
            if mod(numel(varargin),2), error('BOMR:Options','Options must be name/value pairs.'); end
            fields=fieldnames(out); seen=false(size(fields));
            for j=1:2:numel(varargin)
                name=varargin{j};
                if ~(ischar(name)&&isrow(name)||isstring(name)&&isscalar(name)), error('BOMR:Options','Option names must be scalar text.'); end
                ix=find(strcmpi(name,fields));
                if numel(ix)~=1||seen(ix), error('BOMR:Options','Unknown or duplicate option: %s.',string(name)); end
                seen(ix)=true; out.(fields{ix})=varargin{j+1};
            end
        end

        function r=thresholds(r,K)
            if ~iscell(r), r={r,r}; end
            if numel(r)~=2, error('BOMR:Thresholds','Supply one vector or a pair of margin-specific vectors.'); end
            r=reshape(r,1,2);
            for t=1:2
                x=r{t};
                if ~isnumeric(x)||~isreal(x)||numel(x)~=K-1||(~isempty(x)&&~isvector(x))||any(~isfinite(x)|x<2|fix(x)~=x)||any(diff(x)<=0)
                    error('BOMR:Thresholds','Each K=%d model requires exactly K-1 strictly increasing integer thresholds >=2.',K);
                end
                r{t}=double(reshape(x,1,[]));
            end
        end

        function s=spec(cfg)
            s=struct('K',cfg.K,'Thresholds',{cfg.Thresholds},'MarginFamily',cfg.MarginFamily, ...
                'VariancePower',cfg.VariancePower,'Model',cfg.Model,'BasisTolerance',cfg.BasisTolerance);
        end

        function args=optionArguments(cfg)
            names=fieldnames(cfg); args=cell(1,2*numel(names));
            for j=1:numel(names), args{2*j-1}=names{j}; args{2*j}=cfg.(names{j}); end
        end

        function d=data(d,fitting,template)
            if isnumeric(d), d=struct('Y',d); end
            if ~isstruct(d)||~isscalar(d), error('BOMR:Data','Data must be a scalar struct or n-by-2 Y.'); end
            allowed={'Y','X','W','Z','LogOffset1','LogOffset2','Cluster','HasResponse'};
            if any(~ismember(fieldnames(d),allowed)), error('BOMR:Data','Unknown data field; shared X/W/Z are the paper contract.'); end
            n=[];
            for nm={'Y','X','W','Z'}
                if isfield(d,nm{1})&&~isempty(d.(nm{1})), n=size(d.(nm{1}),1); break; end
            end
            if isempty(n)||n<1, error('BOMR:Data','Cannot infer a positive row count.'); end
            observed=isfield(d,'Y')&&~isempty(d.Y);
            if isfield(d,'HasResponse')
                BOMR.logicalScalar(d.HasResponse,'HasResponse');
                if ~d.HasResponse, observed=false; end
            end
            if fitting&&~observed, error('BOMR:Data','Fitting requires observed Y.'); end
            if observed
                BOMR.matrix(d.Y,'Y');
                if ~isequal(size(d.Y),[n,2])||any(d.Y<0|fix(d.Y)~=d.Y,'all')
                    error('BOMR:Data','Y must have two nonnegative integer count columns.');
                end
                d.Y=double(d.Y);
            else
                d.Y=zeros(n,2);
            end
            d.HasResponse=observed;
            for nm={'X','W','Z'}
                f=nm{1};
                if ~isfield(d,f)||isempty(d.(f))
                    if ~isempty(template)&&size(template.(f),2)~=1
                        error('BOMR:Data','Prediction must supply %s with the training columns.',f);
                    end
                    d.(f)=ones(n,1);
                end
                BOMR.matrix(d.(f),f);
                d.(f)=double(d.(f));
                if size(d.(f),1)~=n||size(d.(f),2)<1, error('BOMR:Data','Design row/column mismatch.'); end
                if ~isempty(template)&&size(d.(f),2)~=size(template.(f),2), error('BOMR:Data','Prediction design columns differ from training.'); end
                if fitting&&rank(d.(f))<size(d.(f),2), error('BOMR:Data','%s must have full column rank for fitting.',f); end
            end
            for nm={'LogOffset1','LogOffset2'}
                f=nm{1}; if ~isfield(d,f)||isempty(d.(f)), d.(f)=zeros(n,1); end
                BOMR.matrix(d.(f),f);
                d.(f)=double(d.(f));
                if ~isequal(size(d.(f)),[n,1]), error('BOMR:Data','Offsets must be n-by-1.'); end
            end
            if ~isfield(d,'Cluster')||isempty(d.Cluster), d.Cluster=[];
            else
                if ~isvector(d.Cluster)||numel(d.Cluster)~=n||any(ismissing(d.Cluster))
                    error('BOMR:Data','Cluster must contain n nonmissing labels.');
                end
                if isnumeric(d.Cluster)&&any(~isfinite(d.Cluster)), error('BOMR:Data','Nonfinite cluster label.'); end
                d.Cluster=string(d.Cluster(:));
                if any(strlength(d.Cluster)==0), error('BOMR:Data','Empty cluster label.'); end
            end
        end

        function p=checkedParameters(p,d,cfg)
            if ~isstruct(p)||~isscalar(p), error('BOMR:Parameters','Parameters must be a scalar struct.'); end
            if any(~ismember(fieldnames(p),{'Beta','Delta','Gamma','Tau','Specification'}))
                error('BOMR:Parameters','Use Beta, Delta, Gamma, Tau and optional saved Specification. Gamma is not Theta or legacy Association.');
            end
            dims=[size(d.X,2),size(d.W,2),size(d.Z,2)];
            if ~isfield(p,'Beta'), error('BOMR:Parameters','Beta is required.'); end
            if ~isfield(p,'Delta')
                if any(cfg.MarginFamily~="Poisson"), error('BOMR:Parameters','Delta is required for non-Poisson margins.'); end
                p.Delta=zeros(dims(2),2);
            end
            if ~isfield(p,'Gamma'), p.Gamma=zeros((cfg.K+1)^2,dims(3)); end
            shapes={[dims(1),2],[dims(2),2],[(cfg.K+1)^2,dims(3)]}; fields={'Beta','Delta','Gamma'};
            for j=1:3
                x=p.(fields{j});
                if ~isnumeric(x)||~isreal(x)||~isequal(size(x),shapes{j})||any(~isfinite(x),'all')
                    error('BOMR:Parameters','Wrong shape or nonfinite %s.',fields{j});
                end
                p.(fields{j})=double(x);
            end
            if any(p.Delta(:,cfg.MarginFamily=="Poisson")~=0,'all'), error('BOMR:Parameters','Poisson Delta columns must be zero.'); end
            mask=BOMR.active(cfg);
            if any(p.Gamma(~mask,:)~=0,'all'), error('BOMR:Parameters','Restricted Gamma coordinates must be exactly zero.'); end
            p.Tau=cfg.Tau; p.Specification=BOMR.spec(cfg);
        end

        function mask=active(cfg)
            mask=true((cfg.K+1)^2,1);
            if strcmp(cfg.Model,'Independent'), mask(:)=false;
            elseif strcmp(cfg.Model,'Occurrence'), mask(2:end)=false; end
        end

        function th=pack(p,d,cfg)
            if isfield(p,'Tau')&&~cfg.EstimateTau&&p.Tau~=cfg.Tau
                error('BOMR:Parameters','InitialParameters.Tau must equal the fixed Tau option.');
            end
            if isfield(p,'Tau'), cfg.Tau=p.Tau; end
            p=BOMR.checkedParameters(p,d,cfg); th=p.Beta(:);
            for t=1:2, if cfg.MarginFamily(t)~="Poisson", th=[th;p.Delta(:,t)]; end, end %#ok<AGROW>
            g=p.Gamma(BOMR.active(cfg),:); th=[th;g(:)];
            if cfg.EstimateTau, th=[th;log(p.Tau)]; end
        end

        function p=unpack(th,d,cfg)
            nx=size(d.X,2); nw=size(d.W,2); nz=size(d.Z,2); ix=2*nx;
            p=struct('Beta',reshape(th(1:ix),nx,2),'Delta',zeros(nw,2), ...
                'Gamma',zeros((cfg.K+1)^2,nz),'Tau',cfg.Tau,'Specification',BOMR.spec(cfg));
            for t=1:2
                if cfg.MarginFamily(t)~="Poisson", p.Delta(:,t)=th(ix+(1:nw)); ix=ix+nw; end
            end
            mask=BOMR.active(cfg); ng=sum(mask)*nz;
            p.Gamma(mask,:)=reshape(th(ix+(1:ng)),sum(mask),nz); ix=ix+ng;
            if cfg.EstimateTau, p.Tau=exp(th(ix+1)); ix=ix+1; end
            if ix~=numel(th), error('BOMR:Parameters','Parameter-vector length mismatch.'); end
        end

        function m=margin(mu,phi,nu,isPoisson)
            n=numel(mu); t=zeros(n,1); r=inf(n,1);
            if ~isPoisson, t=phi.*mu.^(nu-1); r=mu./t; end
            if any(~isfinite(mu)|mu<=0)||(~isPoisson&&any(~isfinite(t)|t<=0|~isfinite(r)|r<=0))
                error('BOMR:Numerics','Unrepresentable positive mean/dispersion/shape.');
            end
            if isPoisson, logpi=-mu; else, logpi=-r.*log1p(t); end
            pi=exp(logpi); q=-expm1(logpi);
            if any(pi<=0|q<=0|~isfinite(logpi)), error('BOMR:Numerics','Zero/positive probability is numerically degenerate.'); end
            m=struct('Mu',mu,'Phi',phi,'Nu',nu,'Poisson',isPoisson,'T',t,'R',r,'LogPZero',logpi,'PZero',pi,'PPositive',q);
        end

        function lp=mass(y,m)
            if m.Poisson, lp=-m.Mu+y.*log(m.Mu)-gammaln(y+1);
            else
                lp=-betaln(m.R,y+1)-log(m.R)-log1p(y./m.R) ...
                    -m.R.*log1p(m.T)+y.*(log(m.T)-log1p(m.T));
                % Avoid cancellation in betaln for very large NB shape.
                % Stirling's log-gamma ratio remainder is <1e-38 here;
                % this evaluates the NB mass, not a Poisson approximation.
                use=m.R>1e5;
                if any(use)
                    r=m.R(use); yy=y(use); x=r+yy;
                    correction=@(v) 1./(12*v)-1./(360*v.^3)+1./(1260*v.^5);
                    ratio=(x-.5).*log1p(yy./r)-yy+correction(x)-correction(r);
                    lp(use)=-r.*log1p(m.T(use))+yy.*(log(m.Mu(use))-log1p(m.T(use))) ...
                        -gammaln(yy+1)+ratio;
                end
            end
        end

        function z=pgfLog(m,s)
            if m.Poisson, z=m.Mu.*(s-1); else, z=-m.R.*log1p(m.T.*(1-s)); end
        end

        function value=positivePower(m,tau,power)
        % E[exp(-power*tau*(Y-1)) | Y>0], using log(PGF-pi).
            z=exp(-power*tau);
            if m.Poisson, delta=m.Mu*z;
            else, delta=-m.R.*log1p(-(m.T./(1+m.T))*z); end
            ld=zeros(size(delta)); small=delta<40;
            ld(small)=log(expm1(delta(small)));
            ld(~small)=delta(~small)+log1p(-exp(-delta(~small)));
            value=exp(m.LogPZero+ld+power*tau-log(m.PPositive));
            if any(~isfinite(value)), error('BOMR:Numerics','Unrepresentable conditional PGF moment.'); end
        end

        function b=basis(m,rs,tau,cfg)
            n=numel(m.Mu); K=cfg.K; s=exp(-tau);
            if ~isfinite(tau)||tau<=0||s<=0||~isfinite(1/s^2), error('BOMR:Numerics','Tau is outside the representable feature/link domain.'); end
            means=zeros(n,K); second=zeros(n,K,K); eyraw=zeros(n,K);
            means(:,1)=BOMR.positivePower(m,tau,1);
            second(:,1,1)=BOMR.positivePower(m,tau,2);
            lg=BOMR.pgfLog(m,s);
            if m.Poisson, eyraw(:,1)=m.Mu.*exp(lg);
            else, eyraw(:,1)=m.Mu.*exp(lg)./(1+m.T*(1-s)); end
            % Every hinge has finite support; these sums are exact, not tail truncation.
            if K>1
                for y=1:rs(end)-1
                    f=exp(BOMR.mass(repmat(y,n,1),m)); g=BOMR.raw(repmat(y,n,1),rs,tau);
                    for k=2:K
                        means(:,k)=means(:,k)+f.*g(:,k)./m.PPositive;
                        eyraw(:,k)=eyraw(:,k)+y*f.*g(:,k);
                        for j=1:k
                            second(:,j,k)=second(:,j,k)+f.*g(:,j).*g(:,k)./m.PPositive;
                            second(:,k,j)=second(:,j,k);
                        end
                    end
                end
            end
            G=second-means.*reshape(means,n,1,K); C=zeros(n,K,K); v=zeros(n,K);
            for k=1:K
                row=zeros(n,K); row(:,k)=1;
                % Reorthogonalization changes only roundoff, not the GS definition.
                for pass=1:2
                    for j=1:k-1
                        cj=reshape(C(:,j,:),n,K); gc=sum(G.*reshape(cj,n,1,K),3);
                        coef=sum(row.*gc,2)./v(:,j); row=row-coef.*cj;
                    end
                end
                gc=sum(G.*reshape(row,n,1,K),3); v(:,k)=sum(row.*gc,2);
                if any(~isfinite(v(:,k))|v(:,k)<=0|v(:,k)<=cfg.BasisTolerance*abs(G(:,k,k)))
                    error('BOMR:BasisDegenerate','Feature H%d is numerically dependent/unsupported; change the declared design or lower K, not the covariance.',k);
                end
                C(:,k,:)=reshape(row,n,1,K);
            end
            rawScale=[s,ones(1,K-1)]; kernelScale=rawScale/s;
            b=struct('Margin',m,'Thresholds',rs,'Tau',tau,'MeanRaw',means,'Transform',C, ...
                'RawCovariance',G,'GSVariance',v,'RawScale',rawScale,'KernelScale',kernelScale);
            nodes=[0,1,rs,Inf]; vertices=zeros(n,K+2,K+1);
            for j=1:K+2, vertices(:,j,:)=reshape(BOMR.features(b,repmat(nodes(j),n,1),true),n,1,K+1); end
            b.Vertices=vertices;
            b.FeatureVariance=[m.PZero.*m.PPositive,m.PPositive.*v.*rawScale.^2];
            b.ScaledVariance=[m.PZero.*m.PPositive,m.PPositive.*v.*kernelScale.^2];
            b.ConditionalVariance=v.*rawScale.^2;
            cm=BOMR.transform(eyraw-m.Mu.*means,C).*kernelScale;
            b.CountMoment=[-m.PZero.*m.Mu,cm];
            if any(~isfinite(vertices),'all')||any(~isfinite(b.ScaledVariance),'all')
                error('BOMR:Numerics','Nonfinite basis geometry.');
            end
        end

        function g=raw(y,rs,tau)
            g=zeros(numel(y),numel(rs)+1); g(:,1)=exp(-tau*(max(y,1)-1));
            for j=1:numel(rs)
                use=y<rs(j); yy=y(use);
                g(use,j+1)=exp(-tau*(max(yy,1)-1)).*(-expm1(-tau*(rs(j)-max(yy,1))))/(-expm1(-tau*(rs(j)-1)));
            end
        end

        function h=transform(x,C)
            n=size(x,1); K=size(x,2); h=zeros(n,K);
            for j=1:K, h(:,j)=sum(x.*reshape(C(:,j,:),n,K),2); end
        end

        function a=features(b,y,scaled)
            h=BOMR.transform(BOMR.raw(y,b.Thresholds,b.Tau)-b.MeanRaw,b.Transform);
            if scaled, h=h.*b.KernelScale; else, h=h.*b.RawScale; end
            h(y==0,:)=0;
            a=[double(y==0)-b.Margin.PZero,h];
        end

        function value=bilinear(a,b,theta)
            L=size(a,2); value=zeros(size(a,1),1);
            for j=1:L
                value=value+b(:,j).*sum(a.*theta(:,(j-1)*L+(1:L)),2);
            end
        end

        function out=cornerPredictors(r1,r2,eta)
            n=size(eta,1); V=size(r1,2); L=size(r1,3);
            U=reshape(eta',L,L,n);
            C=pagemtimes(pagemtimes(permute(r1,[2,3,1]),U),permute(r2,[3,2,1]));
            out=reshape(C,V^2,n)';
        end

        function value=lse(x)
            mx=max(x,[],2); value=mx+log(sum(exp(x-mx),2));
        end

        function c=components(d,p,cfg)
            n=size(d.X,1); mu=exp(d.X*p.Beta+[d.LogOffset1,d.LogOffset2]);
            phi=zeros(n,2); margins=cell(1,2); bases=cell(1,2);
            for t=1:2
                pois=cfg.MarginFamily(t)=="Poisson";
                if ~pois, phi(:,t)=exp(d.W*p.Delta(:,t)); end
                margins{t}=BOMR.margin(mu(:,t),phi(:,t),cfg.VariancePower(t),pois);
                bases{t}=BOMR.basis(margins{t},cfg.Thresholds{t},p.Tau,cfg);
            end
            eta=d.Z*p.Gamma'; cc=1+log((cfg.K+2)^2);
            pred=BOMR.cornerPredictors(bases{1}.Vertices,bases{2}.Vertices,eta);
            den=1+BOMR.lse(-cc*pred);
            scaled=cc*eta./den; corners=1+cc*pred./den;
            scale=kron([1,repmat(exp(p.Tau),1,cfg.K)],[1,repmat(exp(p.Tau),1,cfg.K)]);
            theta=scaled.*scale;
            if any(~isfinite(theta),'all')||any(~isfinite(corners)|corners<=0,'all')||any(den<=0|~isfinite(den))
                error('BOMR:Admissibility','Strict vertex-interior link failed in floating point.');
            end
            c=struct('Mu',mu,'Phi',phi,'PZero',[margins{1}.PZero,margins{2}.PZero], ...
                'PPositive',[margins{1}.PPositive,margins{2}.PPositive], ...
                'Margins',{margins},'Basis',{bases},'ThetaRows',theta,'ScaledTheta',scaled, ...
                'Corners',corners,'Denominator',den);
        end

        function [lp,c]=logPMF(d,p,cfg)
            c=BOMR.components(d,p,cfg);
            a=BOMR.features(c.Basis{1},d.Y(:,1),true); b=BOMR.features(c.Basis{2},d.Y(:,2),true);
            fac=1+BOMR.bilinear(a,b,c.ScaledTheta);
            if any(fac<=0|~isfinite(fac)), error('BOMR:Admissibility','Invalid interaction factor.'); end
            lp=BOMR.mass(d.Y(:,1),c.Margins{1})+BOMR.mass(d.Y(:,2),c.Margins{2})+log(fac);
            if any(~isfinite(lp)), error('BOMR:Numerics','Nonfinite log probability.'); end
        end

        function q=distribution(d,p,cfg)
            [lp,c]=BOMR.logPMF(d,p,cfg); n=size(d.X,1); L=cfg.K+1;
            if ~d.HasResponse, lp(:)=NaN; end
            v1=c.Basis{1}.ScaledVariance; v2=c.Basis{2}.ScaledVariance;
            qr=zeros(n,L^2);
            for j=1:L, qr(:,(j-1)*L+(1:L))=c.ScaledTheta(:,(j-1)*L+(1:L)).*sqrt(v1.*v2(:,j)); end
            energy=qr.^2; bb=energy(:,1); hb=sum(energy(:,2:L),2);
            bh=sum(energy(:,1+L:L:L^2),2);
            hhmask=true(L); hhmask(1,:)=false; hhmask(:,1)=false;
            hh=sum(energy(:,hhmask(:)),2);
            grouped=[bb,bh,hb,hh]; total=sum(energy,2); shares=nan(n,4);
            use=total>0; shares(use,:)=grouped(use,:)./total(use);
            cov=BOMR.bilinear(c.Basis{1}.CountMoment,c.Basis{2}.CountMoment,c.ScaledTheta);
            vars=c.Mu.*(1+[c.Margins{1}.T,c.Margins{2}.T]);
            q=struct('Mu',c.Mu,'Dispersion',c.Phi,'VariancePower',cfg.VariancePower, ...
                'Variance',vars,'PZero',c.PZero,'PPositive',c.PPositive,'Tau',p.Tau, ...
                'ThetaRows',c.ThetaRows,'Theta',reshape(c.ThetaRows',L,L,n), ...
                'QRows',qr,'Q',reshape(qr',L,L,n),'FeatureCorrelation',reshape(qr',L,L,n), ...
                'FeatureVariance1',c.Basis{1}.FeatureVariance,'FeatureVariance2',c.Basis{2}.FeatureVariance, ...
                'ConditionalFeatureVariance1',c.Basis{1}.ConditionalVariance,'ConditionalFeatureVariance2',c.Basis{2}.ConditionalVariance, ...
                'Divergence',total,'DivergenceContributions',grouped,'DivergenceShares',shares, ...
                'ContributionOrder',{{'BB','BH','HB','HH'}},'CountCovariance',cov,'CountCorrelation',cov./sqrt(prod(vars,2)), ...
                'JointZeroProbability',prod(c.PZero,2).*(1+c.ThetaRows(:,1).*prod(c.PPositive,2)), ...
                'JointPositiveProbability',prod(c.PPositive,2).*(1+c.ThetaRows(:,1).*prod(c.PZero,2)), ...
                'LogPMF',lp,'MeanLogScore',mean(lp),'Admissible',true(n,1),'CornerFactors',c.Corners, ...
                'MinCornerFactor',min(c.Corners,[],2),'LinkDenominator',c.Denominator, ...
                'Vertices1',c.Basis{1}.Vertices,'Vertices2',c.Basis{2}.Vertices, ...
                'Parameters',p,'Specification',BOMR.spec(cfg));
            if d.HasResponse
                q.Features1=BOMR.features(c.Basis{1},d.Y(:,1),false);
                q.Features2=BOMR.features(c.Basis{2},d.Y(:,2),false);
            else
                q.Features1=[]; q.Features2=[];
            end
        end

        function [prob,Ea]=intervalFeatures(b,lo,hi)
            m=b.Margin; n=numel(lo); K=numel(b.Thresholds)+1;
            prob=BOMR.intervalMass(m,lo,hi); positive=BOMR.intervalMass(m,max(1,lo),hi);
            eraw=zeros(n,K); s=exp(-b.Tau); tilt=m;
            tilt.Mu=m.Mu*s./(1+m.T*(1-s)); tilt.T=m.T*s./(1+m.T*(1-s));
            if m.Poisson, tilt.LogPZero=-tilt.Mu; else, tilt.LogPZero=-m.R.*log1p(tilt.T); end
            tilt.PZero=exp(tilt.LogPZero); tilt.PPositive=-expm1(tilt.LogPZero);
            fm=BOMR.intervalMass(tilt,max(1,lo),hi);
            eraw(:,1)=exp(BOMR.pgfLog(m,s)+b.Tau+log(fm));
            if K>1
                for y=1:b.Thresholds(end)-1
                    mask=lo<=y & hi>=y; f=exp(BOMR.mass(repmat(y,n,1),m)).*mask;
                    g=BOMR.raw(repmat(y,n,1),b.Thresholds,b.Tau);
                    eraw(:,2:end)=eraw(:,2:end)+f.*g(:,2:end);
                end
            end
            H=BOMR.transform(eraw-positive.*b.MeanRaw,b.Transform).*b.KernelScale;
            Ea=[m.PZero.*(lo==0)-m.PZero.*prob,H];
        end

        function mass=intervalMass(m,lo,hi)
            [fl,sl]=BOMR.cdf(m,lo-1); [fh,sh]=BOMR.cdf(m,hi);
            mass=fh-fl; use=fl>.5; mass(use)=sl(use)-sh(use); mass(hi<lo)=0;
            if any(mass< -1e-13|mass>1+1e-13|~isfinite(mass)), error('BOMR:Numerics','Invalid marginal interval mass.'); end
        end

        function [f,s]=cdf(m,k)
            f=zeros(size(k)); s=ones(size(k)); f(isinf(k))=1; s(isinf(k))=0;
            atzero=k==0; f(atzero)=m.PZero(atzero); s(atzero)=m.PPositive(atzero);
            use=isfinite(k)&k>0;
            if m.Poisson
                f(use)=gammainc(m.Mu(use),k(use)+1,'upper'); s(use)=gammainc(m.Mu(use),k(use)+1,'lower');
            else
                % Use the accurately represented side of the beta CDF.
                % 1/(1+t) loses relative accuracy in its complement near Poisson.
                large=use&m.R>1e5;
                if any(large)
                    [f(large),s(large)]=BOMR.largeShapeCDF(BOMR.subMargin(m,large),k(large));
                end
                low=use&~large&m.T<=1; high=use&~large&m.T>1;
                x=m.T(low)./(1+m.T(low));
                f(low)=betainc(x,k(low)+1,m.R(low),'upper');
                s(low)=betainc(x,k(low)+1,m.R(low));
                f(high)=betainc(1./(1+m.T(high)),m.R(high),k(high)+1);
                s(high)=betainc(1./(1+m.T(high)),m.R(high),k(high)+1,'upper');
            end
        end

        function [f,s]=largeShapeCDF(m,k)
        % MATLAB betainc can lose accuracy for huge shape, even if its argument
        % is represented accurately. Sum the lower finite CDF below the mean;
        % above it, use the NB mass recurrence with a geometric remainder bound.
        % No fixed support cutoff, Poisson substitution, or renormalization.
            f=zeros(size(k)); s=f; lower=k<m.Mu;
            if any(lower)
                a=BOMR.subMargin(m,lower); limits=k(lower);
                term=a.PZero; total=term;
                for y=1:max(limits)
                    term=term.*(a.Mu+(y-1)*a.T)./(y*(1+a.T));
                    total=total+term.*(y<=limits);
                end
                f(lower)=total; s(lower)=1-total;
            end
            upper=~lower;
            if any(upper)
                a=BOMR.subMargin(m,upper); y=k(upper)+1;
                term=exp(BOMR.mass(y,a)); total=term; done=false(size(y));
                for iteration=1:10000
                    ratio=(a.Mu+y.*a.T)./((y+1).*(1+a.T));
                    bound=term.*ratio./(1-ratio);
                    done=done|(ratio<1&bound<=eps*total);
                    if all(done), break; end
                    term(~done)=term(~done).*ratio(~done);
                    total(~done)=total(~done)+term(~done); y(~done)=y(~done)+1;
                end
                if ~all(done), error('BOMR:Numerics','Large-shape CDF remainder could not be certified.'); end
                s(upper)=total; f(upper)=1-total;
            end
        end

        function y=draw(m)
            lambda=m.Mu;
            if ~m.Poisson, lambda=randg(m.R).*m.T; end
            y=poissrnd(lambda);
        end

        function m=subMargin(m,ix)
            fields={'Mu','Phi','T','R','LogPZero','PZero','PPositive'};
            for j=1:numel(fields), m.(fields{j})=m.(fields{j})(ix,:); end
        end

        function b=subBasis(b,ix)
            b.Margin=BOMR.subMargin(b.Margin,ix);
            for nm={'MeanRaw','Transform','RawCovariance','GSVariance','Vertices','FeatureVariance','ScaledVariance','ConditionalVariance','CountMoment'}
                x=b.(nm{1}); b.(nm{1})=x(ix,:,:);
            end
        end

        function p=initial(d,cfg)
            n=size(d.X,1); p=struct('Beta',zeros(size(d.X,2),2),'Delta',zeros(size(d.W,2),2), ...
                'Gamma',zeros((cfg.K+1)^2,size(d.Z,2)),'Tau',cfg.Tau,'Specification',BOMR.spec(cfg));
            for t=1:2
                offset=d.(sprintf('LogOffset%d',t)); y=d.Y(:,t);
                p.Beta(:,t)=d.X\(log(y+.5)-offset);
                if all(d.X(:,1)==1)
                    mu=exp(d.X*p.Beta(:,t)+offset);
                    p.Beta(1,t)=p.Beta(1,t)+log(max(mean(y),.1)/mean(mu));
                end
                if cfg.MarginFamily(t)~="Poisson"
                    phi=max(.1,(var(y)-mean(y))/max(.1,mean(y))^cfg.VariancePower(t));
                    p.Delta(:,t)=d.W\repmat(log(phi),n,1);
                end
            end
        end

        function fit=fitOne(d,cfg,p)
            seed=BOMR.pack(p,d,cfg); n=size(d.Y,1); k=numel(seed);
            if n<=k, error('BOMR:Data','Need more observations than fitted parameters (%d).',k); end
            timer=tic; work=BOMR.compressLikelihood(d); initial=BOMR.objective(seed,work,cfg);
            if ~isfinite(initial)||initial>=1e29, error('BOMR:Initial','Initial model is outside the numerically supported basis domain. Supply defensible InitialParameters.'); end
            % Fixed optimizer coordinates; the statistical features and Gamma
            % remain exactly those of the paper. This matters for small higher H.
            scale=BOMR.optimizationScale(d,BOMR.unpack(seed,d,cfg),cfg);
            opts=optimoptions('fminunc','Algorithm','quasi-newton','Display',cfg.Display, ...
                'FiniteDifferenceType','central','MaxIterations',cfg.MaxIterations, ...
                'MaxFunctionEvaluations',cfg.MaxFunctionEvaluations,'OptimalityTolerance',cfg.OptimalityTolerance, ...
                'StepTolerance',cfg.StepTolerance,'FunctionTolerance',cfg.FunctionTolerance);
            best=initial; th=seed; flag=0; optimizer=struct; records=cell(cfg.NumStarts,1);
            for j=1:cfg.NumStarts
                start=seed;
                if j>1, start=start+.06*scale.*cos((1:k)'*(j-1)); end
                [a,v,ef,op]=fminunc(@(x)BOMR.objective(scale.*x,work,cfg),start./scale,opts);
                a=scale.*a;
                records{j}=struct('ParameterVector',a,'NegativeLogLikelihood',v*n,'ExitFlag',ef,'Optimizer',op);
                if isfinite(v)&&(v<best||(abs(v-best)<1e-11&&ef>flag))
                    best=v; th=a; flag=ef; optimizer=op;
                end
            end
            p=BOMR.unpack(th,d,cfg); [lp,c]=BOMR.logPMF(d,p,cfg);
            scores=BOMR.scores(th,d,cfg,scale); grad=max(abs(mean(scores,1)));
            scaledGrad=max(abs(mean(scores,1).*scale'));
            converged=flag>0&&scaledGrad<cfg.ScoreTolerance;
            H=nan(k); C=H; modelC=H; pd=false; condno=Inf; stable=false; discrepancy=NaN;
            G=NaN; scoreRank=NaN; covarianceType='Not computed'; refinements=0;
            if cfg.ComputeInference
                step=2e-4; H=BOMR.hessian(th,work,cfg,step,scale); H2=BOMR.hessian(th,work,cfg,2*step,scale);
                discrepancy=norm(scale.*(H-H2).*scale','fro')/max(1,norm(scale.*H.*scale','fro'));
                while discrepancy>=.015&&refinements<3
                    H2=H; step=step/2; H=BOMR.hessian(th,work,cfg,step,scale);
                    discrepancy=norm(scale.*(H-H2).*scale','fro')/max(1,norm(scale.*H.*scale','fro')); refinements=refinements+1;
                end
                stable=isfinite(discrepancy)&&discrepancy<.015;
                if all(isfinite(H),'all')
                    scaledH=scale.*((H+H')/2).*scale';
                    ev=eig(scaledH); pd=all(ev>max(1,max(abs(ev)))*1e-10);
                    if pd
                        condno=max(ev)/min(ev); modelC=scale.*(scaledH\eye(k)).*scale'; modelC=(modelC+modelC')/2;
                        C=modelC; covarianceType='Observed information';
                    end
                end
                if ~isempty(d.Cluster)
                    [~,~,g]=unique(d.Cluster); G=max(g); sums=zeros(G,k);
                    for j=1:k, sums(:,j)=accumarray(g,scores(:,j)); end
                    if all(isfinite(sums),'all'), scoreRank=rank(sums); end
                    if G>1&&isfinite(scoreRank)
                        C=modelC*((G/(G-1)*(n-1)/(n-k))*(sums'*sums))*modelC;
                        C=(C+C')/2;
                    else
                        C=nan(k);
                    end
                    covarianceType='Cluster-robust sandwich';
                end
            end
            near=min(c.Corners,[],'all')<1e-6;
            reliable=cfg.ComputeInference&&converged&&pd&&condno<1e8&&stable&&~near&&all(isfinite(C),'all');
            if ~isempty(d.Cluster), reliable=reliable&&G>k&&scoreRank==k; end
            se=nan(k,1); valid=isfinite(diag(C))&diag(C)>0; se(valid)=sqrt(diag(C(valid,valid)));
            names=BOMR.parameterNames(d,cfg); z=th./se;
            pvalues=erfc(abs(z)/sqrt(2)); low=th-1.96*se; high=th+1.96*se;
            if ~reliable, z(:)=NaN; pvalues(:)=NaN; low(:)=NaN; high(:)=NaN; end
            coeff=table(names,th,se,z,pvalues,low,high, ...
                'VariableNames',{'Parameter','Estimate','StandardError','Z','PValue','CI95Low','CI95High'});
            diagnostics=struct('InferenceReliable',reliable,'PositiveDefinite',pd,'ConditionNumber',condno, ...
                'CurvatureStable',stable,'CurvatureRelativeDifference',discrepancy,'CurvatureRefinements',refinements, ...
                'MeanScoreInfinityNorm',grad,'NearBoundary',near,'MinCornerFactor',min(c.Corners,[],'all'), ...
                'ScaledMeanScoreInfinityNorm',scaledGrad,'ConditioningCoordinates','Fixed optimization scale', ...
                'NumClusters',G,'ClusterScoreRank',scoreRank,'NumJointPositive',sum(all(d.Y>0,2)), ...
                'MinimumConditionalFeatureVariance',min([c.Basis{1}.ConditionalVariance,c.Basis{2}.ConditionalVariance],[],'all'));
            fit=struct('Model',cfg.Model,'K',cfg.K,'Parameters',p,'ParameterVector',th, ...
                'Coefficients',coeff,'Covariance',C,'ModelBasedCovariance',modelC,'CovarianceType',covarianceType, ...
                'ObservedInformation',H,'PerObservationScores',scores,'LogLikelihood',sum(lp), ...
                'PerObservationLogLikelihood',lp,'NumParameters',k,'AIC',-2*sum(lp)+2*k,'BIC',-2*sum(lp)+log(n)*k, ...
                'Converged',converged,'ExitFlag',flag,'Optimizer',optimizer,'Starts',{records}, ...
                'OptimizationScale',scale,'LikelihoodRows',size(work.Y,1),'SampleSize',n, ...
                'Diagnostics',diagnostics,'Seconds',toc(timer),'Specification',BOMR.spec(cfg));
            if ~converged, warning('BOMR:Convergence','%s K=%d failed the optimizer/score audit.',cfg.Model,cfg.K); end
            if cfg.ComputeInference&&~reliable, warning('BOMR:Inference','%s K=%d inference is flagged; inspect Diagnostics.',cfg.Model,cfg.K); end
        end

        function v=objective(th,d,cfg)
            try
                p=BOMR.unpack(th,d,cfg); lp=BOMR.logPMF(d,p,cfg);
                if isfield(d,'LikelihoodWeight'), v=-sum(d.LikelihoodWeight.*lp)/sum(d.LikelihoodWeight);
                else, v=-mean(lp); end
            catch ex
                if ismember(ex.identifier,{'BOMR:Numerics','BOMR:BasisDegenerate','BOMR:Admissibility'})
                    v=1e30; return
                end
                rethrow(ex)
            end
        end

        function out=compressLikelihood(d)
        % Exact frequency grouping, never a distributional approximation.
        % Scores and cluster covariance still use every original observation.
            signature=[d.X,d.W,d.Z,d.LogOffset1,d.LogOffset2,d.Y];
            [~,keep,group]=unique(signature,'rows'); out=d;
            if numel(keep)==size(d.Y,1), return; end
            for nm={'X','W','Z','LogOffset1','LogOffset2','Y'}
                out.(nm{1})=d.(nm{1})(keep,:);
            end
            out.Cluster=[]; out.LikelihoodWeight=accumarray(group,1);
        end

        function scale=optimizationScale(d,p,cfg)
            c=BOMR.components(d,p,cfg); L=cfg.K+1; mask=BOMR.active(cfg);
            scale=ones(2*size(d.X,2)+sum(cfg.MarginFamily~="Poisson")*size(d.W,2),1);
            info=zeros(size(d.X,1),L^2);
            for j=1:L
                info(:,(j-1)*L+(1:L))=c.Basis{1}.ScaledVariance.*c.Basis{2}.ScaledVariance(:,j);
            end
            for z=1:size(d.Z,2)
                diaginfo=mean(info(:,mask).*d.Z(:,z).^2,1)';
                scale=[scale;1./sqrt(diaginfo)]; %#ok<AGROW>
            end
            if cfg.EstimateTau, scale=[scale;1]; end
            if any(~isfinite(scale)|scale<=0), error('BOMR:Numerics','Unrepresentable fixed optimizer scaling.'); end
        end

        function S=scores(th,d,cfg,scale)
            k=numel(th); S=nan(size(d.Y,1),k);
            for j=1:k
                h=1e-5*(scale(j)+abs(th(j))); a=th; b=th; a(j)=a(j)+h; b(j)=b(j)-h;
                try
                    plus=BOMR.logPMF(d,BOMR.unpack(a,d,cfg),cfg);
                    minus=BOMR.logPMF(d,BOMR.unpack(b,d,cfg),cfg);
                    S(:,j)=(plus-minus)/(2*h);
                catch ex
                    if ~ismember(ex.identifier,{'BOMR:Numerics','BOMR:BasisDegenerate','BOMR:Admissibility'}), rethrow(ex); end
                end
            end
        end

        function H=hessian(th,d,cfg,step,scale)
            n=size(d.Y,1); if isfield(d,'LikelihoodWeight'), n=sum(d.LikelihoodWeight); end
            k=numel(th); h=step*(scale+abs(th)); H=nan(k);
            f0=BOMR.objective(th,d,cfg);
            for j=1:k
                ej=zeros(k,1); ej(j)=h(j);
                fp=BOMR.objective(th+ej,d,cfg); fm=BOMR.objective(th-ej,d,cfg);
                if max([fp,fm])<1e29, H(j,j)=n*(fp-2*f0+fm)/h(j)^2; end
                for l=1:j-1
                    el=zeros(k,1); el(l)=h(l);
                    vals=[BOMR.objective(th+ej+el,d,cfg),BOMR.objective(th+ej-el,d,cfg), ...
                        BOMR.objective(th-ej+el,d,cfg),BOMR.objective(th-ej-el,d,cfg)];
                    if max(vals)<1e29, H(j,l)=n*(vals(1)-vals(2)-vals(3)+vals(4))/(4*h(j)*h(l)); H(l,j)=H(j,l); end
                end
            end
        end

        function names=parameterNames(d,cfg)
            names=[compose("beta1_%d",(1:size(d.X,2))');compose("beta2_%d",(1:size(d.X,2))')];
            for t=1:2
                if cfg.MarginFamily(t)~="Poisson", names=[names;compose("delta%d_%d",t,(1:size(d.W,2))')]; end %#ok<AGROW>
            end
            L=cfg.K+1; labels=["B",compose("H%d",1:cfg.K)]; mask=BOMR.active(cfg);
            for z=1:size(d.Z,2)
                for b=1:L
                    for a=1:L
                        if mask(a+(b-1)*L), names(end+1,1)="gamma_"+labels(a)+"_"+labels(b)+"_z"+z; end %#ok<AGROW>
                    end
                end
            end
            if cfg.EstimateTau, names(end+1,1)="log_tau"; end
        end

        function tab=comparison(fits,names,n)
            ll=zeros(numel(names),1); k=ll; conv=false(size(ll)); reliable=conv;
            for j=1:numel(names)
                f=fits.(names{j}); ll(j)=f.LogLikelihood; k(j)=f.NumParameters; conv(j)=f.Converged; reliable(j)=f.Diagnostics.InferenceReliable;
            end
            tab=table(string(names(:)),ll,k,-2*ll+2*k,-2*ll+log(n)*k,conv,reliable, ...
                'VariableNames',{'Model','LogLikelihood','NumParameters','AIC','BIC','Converged','InferenceReliable'});
        end

        function test=restrictionTest(full,reduced,d,cfg,which)
            test=struct('Null',which,'Available',false,'Statistic',NaN,'DegreesOfFreedom', ...
                full.NumParameters-reduced.NumParameters,'PValue',NaN,'Method','','Reason','');
            if cfg.EstimateTau
                test.Reason='Tau is unidentified under the restricted model; ordinary chi-square calibration is invalid.'; return
            end
            if ~full.Diagnostics.InferenceReliable||~reduced.Diagnostics.InferenceReliable
                test.Reason='Both full and restricted inference audits must pass.'; return
            end
            if isempty(d.Cluster)
                stat=2*(full.LogLikelihood-reduced.LogLikelihood);
                if stat< -1e-6, test.Reason='Restricted likelihood exceeds full likelihood; optimization unresolved.'; return; end
                test.Statistic=max(0,stat); test.Method='Same-K fixed-tau likelihood ratio';
            else
                nm=full.Coefficients.Parameter; ix=startsWith(nm,'gamma_');
                if strcmp(which,'Occurrence'), ix=ix & ~startsWith(nm,'gamma_B_B_'); end
                g=full.ParameterVector(ix); C=full.Covariance(ix,ix);
                if any(eig(C)<=0), test.Reason='Restriction covariance is not positive definite.'; return; end
                test.Statistic=g'*(C\g); test.DegreesOfFreedom=numel(g); test.Method='Same-K fixed-tau cluster-robust Wald';
            end
            test.Available=true; test.PValue=gammainc(test.Statistic/2,test.DegreesOfFreedom/2,'upper');
        end

        function b=bounds(b,n,name,allowInf)
            if isnumeric(b)&&isreal(b)&&isequal(size(b),[1,2]), b=repmat(b,n,1); end
            if ~isnumeric(b)||~isreal(b)||~isequal(size(b),[n,2])||any(isnan(b)|b<0|b~=fix(b),'all')||(~allowInf&&any(~isfinite(b),'all'))
                error('BOMR:Data','%s must be nonnegative integer n-by-2 bounds (or a two-element row).',name);
            end
            b=double(b);
        end

        function matrix(x,name)
            if ~isnumeric(x)||~isreal(x)||~ismatrix(x)||any(~isfinite(x),'all')||issparse(x)
                error('BOMR:Data','%s must be a finite real full numeric matrix.',name);
            end
        end

        function positiveScalar(x,name)
            if ~isnumeric(x)||~isreal(x)||~isscalar(x)||~isfinite(x)||x<=0, error('BOMR:Options','%s must be a finite positive scalar.',name); end
        end
        function positiveInteger(x,name)
            BOMR.positiveScalar(x,name);
            if fix(x)~=x, error('BOMR:Options','%s must be an integer.',name); end
        end
        function logicalScalar(x,name)
            if ~(islogical(x)&&isscalar(x)||isnumeric(x)&&isreal(x)&&isscalar(x)&&ismember(x,[0,1]))
                error('BOMR:Options','%s must be a logical scalar.',name);
            end
        end
    end
end
