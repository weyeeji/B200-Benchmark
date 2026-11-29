'use strict';
const $ = id => document.getElementById(id);
const evidence = JSON.parse($('inference-data').textContent);
const fmt = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 3});
const number = n => n == null ? '—' : fmt.format(n);
const mib = n => number(n / 1048576) + ' MiB';
const localBytes = n => n < 65536 ? number(n) + ' B' : mib(n);
const node = (id, name, detail) => ({id, name, detail});
const edge = (from, to, name, detail, type = 'payload') => ({from, to, name, detail, type});
const phase = (short, title, rows, edges, note) => ({short, title, rows, edges, note});
const layouts = {
  deepseek: [
    {id:'ds7',name:'七卡 3P + 两组 2D · 本机实测',pd:true,tp:1,moe:3,ep:1,decodeEp:2,note:'P 的 Attention DP3 / TP1，MoE TP3 / EP1。两个 D 副本各 Attention DP2 / EP2。显存先选角色，再选物理卡。'},
    {id:'ds7w',name:'七卡 3P + 4D · 本机实测',pd:true,tp:1,moe:3,ep:1,decodeEp:4,note:'P 与上档相同。D 使用单组四卡 Attention DP4 / EP4。'},
    {id:'ds6',name:'六卡 2P + 两组 2D · 本机实测',pd:true,tp:2,moe:1,ep:2,decodeEp:2,note:'P 和两个 D 角色的 Attention TP 都是 2，角色内 EP2。'},
    {id:'ds4',name:'四卡 2P + 2D · 本机实测',pd:true,tp:2,moe:1,ep:2,decodeEp:2,note:'P 和 D 均 TP2 / EP2。项目实测过 TCP 和同机 NVLink 配置。'},
    {id:'cpex',name:'CP2 · 四卡 P/D 诊断与算例',pd:true,tp:1,moe:2,ep:1,cp:2,note:'已有四卡 P/D + CP2 的核函数观测。此图用通用 KV/局部结果通信说明算法，另给出一个假设 Gather 的字节算例。'},
    {id:'tp4',name:'TP4 · 纯张量切分算例',tp:4,moe:4,ep:1,note:'同一批激活送进四个权重分片。展示 Ring AllReduce 的流量边界。'},
    {id:'ep4',name:'EP4 · 专家交换算例',tp:1,moe:1,ep:4,explicitEp:true,note:'先固定总共 1,000 个源 token，再计算路由副本。此处采用直发各个远端专家，实际运行时可以用其他原语。'},
    {id:'dp2',name:'两组 TP4 · 八卡合部候选',tp:4,moe:4,ep:1,dp:2,note:'两个完整副本，单个请求只进一组。会话亲和决定复访是否找到缓存。八卡结果待验证。'},
  ],
  glm: [
    {id:'g6',name:'六卡 2P + 4D · 本机实测',pd:true,tp:2,moe:2,ep:1,decodeTp:4,note:'P TP2，D TP4，NIXL 同机。DSA 页和 KDA 循环状态走混合缓存交接。'},
    {id:'g4',name:'四卡 TP4 + MTP · 本机实测',tp:4,moe:4,ep:1,note:'四卡同一 NUMA 域，TP4，实测过 MTP 关闭和开启。P 与 D 保留同一进程内缓存。'},
    {id:'g7',name:'七卡 TP1 × PP7 · 本机实测',tp:1,moe:1,ep:1,pp:7,note:'权重按 9/6/6/6/6/6/6 个文本层切分。实际传输可含 mHC 多流残差，下面 BF16 单隐藏流只给量级。'},
    {id:'g8',name:'4P + 4D · 八卡候选',pd:true,tp:4,moe:4,ep:1,decodeTp:4,note:'两边 TP4 且缓存布局对称。NIXL 与原生 MTP 要分别验证，八卡还没有本机结果。'},
    {id:'ep4',name:'EP4 · 专家交换算例',tp:1,moe:1,ep:4,explicitEp:true,note:'四卡平均放置 288 个路由专家。路由负载均匀和直发远端专家是算例假设。'},
    {id:'dp2',name:'两组 TP4 · 八卡合部候选',tp:4,moe:4,ep:1,dp:2,note:'每组容纳一个模型实例。单个请求留在一组，长期容量需按统一到达率测。'},
    {id:'cpex',name:'CP2 · 长序列算例',tp:1,moe:1,ep:1,cp:2,note:'比较位置分片与组内上下文访问。文档配方按硬件和后端选择 CP，图中的投影不是本机捕获。'},
  ],
};
const geometry = {
  deepseek:{hidden:5120,experts:384,top:6,attention:'CSA2 全局页 + SWA 环形页',aux:'Engram 查表 + mHC 残差',draft:'DSpark'},
  glm:{hidden:4096,experts:288,top:8,attention:'11 层稀疏 MLA + 索引',aux:'34 层 KDA 循环状态 + mHC 残差',draft:'原生 MTP'},
};

function expertDispatch(m, p, n) {
  const assignments=n*m.top;
  const remote=assignments*(1-1/p);
  const rows=[[node('A','源 rank','保存原 token 位置')],[node('J','路由 / 分桶',m.top+' of '+m.experts+' 路由专家')],[node('L','本地专家','激活留在本 rank'),node('P','远端专家','通过 rank 组交换')],[node('B','合并后的激活','按原 token 顺序')]];
  return {rows,edges:[
    edge('A','J','选择专家',number(assignments)+' 个 token→专家分配。共享专家另算。','control'),
    edge('J','L','本地分支','均匀分布算例，期望 '+number(assignments/p)+' 个本地副本。'),
    edge('J','P','跨 rank Dispatch','期望 '+number(remote)+' 个远端副本，共 '+localBytes(remote*m.hidden*2)+' 逻辑发送。'),
    edge('L','B','合并本地专家输出','按 gate 权重累加。'),
    edge('P','B','跨 rank Combine','若回传每个专家的同宽 BF16 结果，再发 '+localBytes(remote*m.hidden*2)+'。'),
  ]};
}

function flowSteps(model, plan, n) {
  const m = geometry[model], isDeepSeek = model === 'deepseek';
  const logical = n * m.hidden * 2;
  const acts = node('A','激活张量',n.toLocaleString('zh-CN') + ' × ' + m.hidden + ' · BF16 档');
  const gpu = node('A','Prefill GPU','每个 rank 的 HBM 和 SM');
  const ram = node('R','主机 DRAM','CPU 数据与页管理');
  const router = node('G','API / 路由','鉴权、分词、会话亲和与队列');
  const client = node('C','客户端','请求与流式响应');
  const disk = node('S','NVMe / 权重文件','checkpoint 或实验开通的 L3');
  const registry = node('M','缓存和路由元数据','块 ID、位置、角色和状态');
  const d = node('D','Decode GPU','本地前缀 + 新到的状态');
  const l1 = node('H','GPU HBM · L1','分配给模型与 KV 的池');
  const peer = node('P','GPU 互联','同机 NVSwitch；跨机要核对 NIC');
  const steps = [];
  steps.push(phase('加载','服务启动时把权重放到各 rank',[[disk],[ram],[node('A','目标 GPU 组','专家、Attention、嵌入、输出头与草稿')]],[
    edge('S','R','读 checkpoint','文件可能直接映射到主机页缓存。网络文件系统另有传输。','storage'),
    edge('R','A','装载或转换权重','按 TP、EP 或 PP 放置。量化块会有 scales、填充和重排。','storage'),
  ],isDeepSeek ? 'Engram 依具体部署放到主机或 GPU。下方显存面板列出证据，启动只做一次。' : 'GLM 的 FP8 主要指权重。KV、KDA 状态、激活与图可能使用不同精度与布局。'));
  steps.push(phase('入口','从文字到输入 ID',[[client],[router],[ram],[gpu]],[
    edge('C','G','HTTP 请求','UTF-8 字节、模板、消息头与采样参数。实际大小按线上请求计。','control'),
    edge('G','R','分词与元数据','出队、模板和稳定的 prefix 路由。','control'),
    edge('R','A','CPU → GPU 输入张量',localBytes(n*4)+'，假设每个 token ID 以 int32 送入。','payload'),
  ],plan.dp ? '同一模型的两个副本各自维护缓存。网关给这条会话只选一组，其组内仍可有 TP。' : 'P/D 的入口可分别给 P 和 D 排队。此步的请求传输远小于模型内部张量。'));
  steps.push(phase('查历史','检查并恢复前缀',[[router],[registry],[l1,ram,disk]],[
    edge('G','M','前缀键与会话','哈希、请求 ID、命中位置和路由信息。','control'),
    edge('M','H','L1 GPU 前缀查找','命中时复用原有设备内位置。Attention 和循环状态均要满足索引条件。','control'),
    edge('M','R','L2 DRAM 查找','只在配置了主机缓存时查找和回填。','storage'),
    edge('M','S','L3 读取任务','只在配置了文件或共享存储并且回填成功时有有效命中。','storage'),
  ],'缓存命中决定下面是否需要回填。没有有效命中时从新输入重算。'));
  steps.push(phase('回填','L2 或 L3 命中时恢复缓存',[[disk],[ram],[l1],[gpu]],[
    edge('S','R','L3 物理读取或文件页命中','分别采集块设备读、文件读取和页缓存。','storage'),
    edge('R','H','L2 → L1 回填','将真实可用块装进目标 rank，以 CUDA 事件确认。直达路径需单独确认。','storage'),
    edge('H','A','复用前缀状态','只对剩余后缀或尾部重放做必要计算。','payload'),
  ],'查中、物理读和真正省下重算是三种计数。历史 DeepSeek 冷 NVMe 固定小样本实读 39.14 MiB、复用 32,256 token。需要开启对应缓存层级才有这条路径。'));
  const ar = (p) => mib(logical * 2*(p-1)/p) + ' 每 rank 发送，接收另计。';
  steps.push(phase('Attention','把输入变为隐藏向量，访问模型历史',[[acts],[node('B',m.attention,'本 rank 的 Attention 状态'),node('F',m.aux,'根据模型更新或读取')],[peer]],[
    edge('A','B','Attention 投影与更新',mib(logical)+' 每份逻辑隐藏张量。FP8 权重与 BF16 激活可并用。'),
    edge('A','F',isDeepSeek ? '读取 Engram 行并更新 mHC' : '更新 KDA 状态与 mHC','每层和每位置操作。软件可能提前预取、融合或复用。',isDeepSeek?'storage':'payload'),
    edge('B','P',plan.tp > 1 ? 'Attention TP 合并算例' : 'Attention TP1',plan.tp > 1 ? '若此点采用 '+plan.tp+' 路 Ring AllReduce，'+ar(plan.tp) : '这个 Attention 组没有 TP 归约。MoE 分组与 Attention 可不同。'),
  ],'数值对应一份逻辑激活和一次代表性操作。层数、调用次数、实际 dtype 与融合不同，不能按整模型层数直接外推。'));
  const ep = expertDispatch(m,plan.ep,n);
  const showEp = plan.ep>1;
  const epNote = showEp ? '总 token 数在 EP 组上合计。图中采用逐专家逻辑收发。实际后端可以使用 Gather/ReduceScatter、融合或其他实现。' :
    '此布局的 Prefill 用张量并行的专家分片或本卡专家。Attention 的卡组可与 MoE 的卡组不同。';
  steps.push(phase('专家','Prefill 路由、执行和合并专家',showEp?ep.rows:[[acts],[node('J','路由与路由专家','当前 EP1，选 '+m.top+' 个路由专家')],[node('L','MoE 权重切片','每个专家可由多个 TP rank 合作')],[node('B','合并后的激活','共享专家与路由专家贡献相加')]],showEp?ep.edges:[
    edge('A','J','本地路由',number(n*m.top)+' 个路由分配。','control'),
    edge('J','L','专家 GEMM','专家矩阵和量化 scale 已装在各卡 HBM。'),
    edge('L','B','复原隐藏张量',plan.moe>1?'MoE TP'+plan.moe+'，代表性 Ring AllReduce '+ar(plan.moe):'该专家组单卡运行。'),
  ],epNote));
  if (plan.pp || plan.cp || plan.dp) {
    const pp = plan.pp, cp = plan.cp, dp = plan.dp;
    steps.push(phase('切分',pp?'流水线阶段交换激活':(cp?'同序列的位置分片要共享上下文':'两个副本各自处理请求'),
      pp ? [[node('A','前一 PP 阶段','持有一段模型层')],[node('P','点对点通信','在相邻阶段传激活')],[node('B','后一 PP 阶段','本地读取自己的权重与状态')]] :
        (cp?[[node('A','CP rank 0',number(Math.ceil(n/2))+' 个本地位置'),node('B','CP rank 1',number(Math.floor(n/2))+' 个本地位置')],[node('P','上下文交换','可使用 Ring、Gather 或分块融合')]] : [[router],[node('A','TP4 副本 A','会话选择此副本'),node('B','TP4 副本 B','可承接其他会话')]]),
      pp?[edge('A','P','发送一条隐藏流',mib(logical)+' 每个相邻边界。'),edge('P','B','下一 PP 阶段接收',number(pp-1)+' 个边界合计 '+mib(logical*(pp-1))+'，只算一条 BF16 隐藏流。')]:
        (cp?[edge('A','P','CP 位置交换算例',mib(Math.ceil(n/2)*512*2)+'，假设在一层 Gather 512 维 BF16 latent。'),edge('B','P','CP 另一分片',mib(Math.floor(n/2)*512*2)+'，真实实现可交换 K/V 或局部结果。')]:
          [edge('G','A','所选请求','普通 DP 无需把这个请求的激活搬给另一模型副本。','control'),edge('G','B','其他会话','会话可被路由至其他副本。','control')]),
      pp?'实际 PP7 的代理张量可能包含多条 mHC 残差流。该单流数字的真实字节、重叠和缓冲需用传输观测确认。':(cp?'CP 切的是同一条长序列的位置。短序列可能走不同执行路径。':'注意力 DP 可与 EP 共用同一组卡。在那种部署里，专家层仍需参加跨卡交换。')));
  }
  const paperCache = isDeepSeek ? Math.floor(n/2)*3*356+n*356 : n*11*512*2;
  steps.push(phase('写缓存','把 Prefill 产生的历史状态写进 HBM',[[gpu],[l1],[ram,disk]],[
    edge('A','H',isDeepSeek?'CSA2 全局与 SWA 局部状态':'DSA 页、索引与 KDA 循环状态',mib(paperCache)+'（'+(isDeepSeek?'报告 FP4 全局子项':'BF16 latent-only 算例')+'）。'),
    edge('H','R','可选 GPU → CPU 备份','L2 write-back / write-through 及异步事件取决于部署。','storage'),
    edge('R','S','可选 CPU → 文件层','L3 写入、落盘、驱逐与页缓存需独立记录。','storage'),
  ],(isDeepSeek?'只数三组压缩率 2 和一组压缩率 1 的全局记录。SWA、尾页、索引布局变化、草稿状态和副本会增加实测。':'只数 11 层的 512 维稀疏 MLA latent。KDA 卷积与循环状态、索引、页和分配器未包含。实际缓存可用 FP8。')));
  steps.push(phase('P/D',plan.pd?'Prefill 把能继续生成的状态交给 Decode':'Prefill 和 Decode 在同一服务里交接',[[gpu,registry],[peer],[d]],[
    edge('A','P',plan.pd?'P → D 数据面':'同进程状态入口',plan.pd?(isDeepSeek?'Mooncake，携带 CSA2 全局页及可用的局部/草稿状态。':'NIXL，携带 DSA 相关页及 KDA 状态。'):'同一 GPU 组保留缓存位置。',plan.pd?'payload':'control'),
    edge('M','P',plan.pd?'块地址与传输控制':'内部元数据','句柄、页号、位置、已命中前缀与完成信号。','control'),
    edge('P','D','D 确认可见后接手','D 本地已命中部分可以少搬。保留队列、等待、重排和实搬字节。','control'),
  ],plan.pd ? '此步与模型内部的 TP/EP 通信是不同链路。没有 1,000-token 本机实搬字节，保留未知。下方实测另有 32K、128K 等点。':'聚合也有 TP、EP、CP 或 PP。这里的 P/D 步没有独立跨池 KV 拷贝。'));
  if (plan.decodeEp) {
    const decode=expertDispatch(m,plan.decodeEp,1);
    steps.push(phase('D 专家','Decode 的专家组处理下一 token',decode.rows,decode.edges,
      '当前请求只新算 1 个 token，实际活跃批或推测验证会带来更多 token。D 侧使用 EP'+plan.decodeEp+'。这里的逐专家 BF16 直发是算例，部署中的后端可使用其他原语。'));
  }
  steps.push(phase('Decode','一次解码或验证读取已有历史',[[d,l1],[node('V',m.draft,'启用时提议与目标验证')],[node('T','采样器','接受 token，更新缓存与位置')]],[
    edge('D','V','选中活跃批并运行目标 / 草稿','普通 Decode 单请求每步新增长度通常为 1。此步单隐藏向量 '+localBytes(m.hidden*2)+'。'),
    edge('H','V','HBM 历史读 / 状态更新',isDeepSeek?'读选中的全局页和局部页，不需要搬出全部 1,000 token。':'读稀疏页并更新 KDA 定长状态。'),
    edge('V','T','验证、采样并提交 token',plan.decodeEp?'D 使用 EP'+plan.decodeEp+'，组内仍可有分发／合并。'+(isDeepSeek?' DSpark 正式基线模拟 3.5。':''):(plan.decodeTp?'D TP'+plan.decodeTp+'，视内核需要合并张量。':'同一个 TP/EP/PP 布局继续运转。'),'result'),
  ],'推测关闭时走普通目标模型。启用时，草稿=候选，目标一次验证可以放出多个 token。通信量取决于活跃请求和验证形状。'));
  steps.push(phase('出包','把 token 变回文字并回给用户',[[node('T','D 采样器','输出 token ID')],[ram],[router],[client]],[
    edge('T','R','ID → 主机与反分词','可将多个 token 合在一次事件里。','result'),
    edge('R','G','文本及 Usage','顺序、完成原因、输入／输出使用量。','result'),
    edge('G','C','SSE 增量输出','首次非空事件与后续事件分别进入 TTFT、TPOT 或 ITL 计量。','result'),
  ],'并发服务还会叠加别的请求。实际 HBM 读写与核函数往往重叠，不能把逻辑流量直接相加当耗时。'));
  return steps;
}

const traffic = {payload:'#087b83',control:'#76508f',storage:'#a25724',result:'#247344'};
let current = 0, playing = null, displayed = [];
const make = (tag, content, className) => {
  const el = document.createElement(tag);
  if (content != null) el.textContent = content;
  if (className) el.className = className;
  return el;
};
const svgMake = (name, attrs) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg',name);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  return el;
};
function fillSelect(el, records, key) {
  el.replaceChildren(...records.map((item,i) => new Option(item.name, key ? item[key] : String(i))));
}
function selectedSteps() {
  const choices = layouts[$('flow-model').value];
  const plan = choices.find(item => item.id === $('flow-layout').value) || choices[0];
  const input = $('flow-tokens');
  const n = input.validity.valid && Number(input.value) >= 1 ? Number(input.value) : 1000;
  input.setAttribute('aria-invalid', String(!input.validity.valid || !input.value));
  $('flow-layout-note').textContent = plan.note + ((!input.validity.valid || !input.value) ? ' 输入需为 1 至 1,048,576 的整数，当前按 1,000 计算。' : '');
  return flowSteps($('flow-model').value,plan,n);
}
function nodePositions() {
  const bounds = $('flow-diagram').getBoundingClientRect();
  const boxes = new Map();
  for (const item of $('flow-nodes').querySelectorAll('.node')) {
    const b = item.getBoundingClientRect();
    boxes.set(item.dataset.id,{x:b.left-bounds.left,y:b.top-bounds.top,w:b.width,h:b.height});
  }
  return boxes;
}
function drawLinks() {
  const svg = $('flow-links');
  const step = displayed[current];
  if (!step) return;
  const boxes = nodePositions();
  const def = svgMake('defs',{});
  for (const [kind,color] of Object.entries(traffic)) {
    const mark = svgMake('marker',{id:'head-'+kind,markerWidth:9,markerHeight:9,refX:8,refY:4.5,orient:'auto',markerUnits:'userSpaceOnUse'});
    mark.append(svgMake('path',{d:'M1 1 L8 4.5 L1 8',fill:'none',stroke:color,'stroke-width':1.5}));
    def.append(mark);
  }
  const paths = step.edges.flatMap(link => {
    const a = boxes.get(link.from), b = boxes.get(link.to);
    if (!a || !b) return [];
    let points;
    if (Math.abs(a.y-b.y)<3) {
      const leftToRight = a.x < b.x;
      const x = leftToRight ? a.x+a.w+2 : a.x-2;
      const target = leftToRight ? b.x-4 : b.x+b.w+4;
      points = 'M'+x+' '+(a.y+a.h/2)+' L'+target+' '+(b.y+b.h/2);
    } else {
      const downward = a.y < b.y;
      const x1=a.x+a.w/2, x2=b.x+b.w/2;
      const y1=downward?a.y+a.h+2:a.y-2, y2=downward?b.y-4:b.y+b.h+4;
      const bend=(y1+y2)/2;
      points = 'M'+x1+' '+y1+' C'+x1+' '+bend+' '+x2+' '+bend+' '+x2+' '+y2;
    }
    return [svgMake('path',{d:points,fill:'none',stroke:traffic[link.type],'stroke-width':'1.8',
      'stroke-dasharray':link.type==='control'?'5 3':'none','marker-end':'url(#head-'+link.type+')'})];
  });
  svg.replaceChildren(def,...paths);
}
function tableRow(names) {
  const row=make('tr');
  names.forEach((name,i) => {
    const cell=make(i===0?'th':'td');
    if (i===0) cell.scope='row';
    cell.append(name instanceof Node ? name : document.createTextNode(name ?? '—'));
    row.append(cell);
  });
  return row;
}
function renderFlow(newLayout=false) {
  displayed=selectedSteps();
  current = Math.min(current, displayed.length-1);
  const step = displayed[current];
  $('step-index').textContent='阶段 '+(current+1)+' / '+displayed.length;
  $('step-title').textContent=step.title;
  $('flow-step-note').textContent=step.note;
  $('flow-prev').disabled=current===0;
  $('flow-next').disabled=current===displayed.length-1;
  $('flow-steps').replaceChildren(...displayed.map((selected,i)=>{
    const b=make('button',selected.short);
    b.type='button';
    b.setAttribute('aria-pressed',String(i===current));
    b.addEventListener('click',()=>{stop();current=i;renderFlow();});
    return b;
  }));
  $('flow-nodes').replaceChildren(...step.rows.map(line=>{
    const row=make('div',null,'node-row');
    row.style.setProperty('--count',line.length);
    for (const x of line) {
      const item=make('div',null,'node');
      item.dataset.id=x.id;
      item.append(make('b',x.name),make('small',x.detail));
      row.append(item);
    }
    return row;
  }));
  $('flow-edges').replaceChildren(...step.edges.map(link=>{
    const row=make('div',null,'edge-line');
    const from=step.rows.flat().find(x=>x.id===link.from);
    const to=step.rows.flat().find(x=>x.id===link.to);
    row.style.setProperty('--edge-color',traffic[link.type]);
    row.append(make('b',link.name+' · '+from.name+' → '+to.name),make('small',link.detail));
    return row;
  }));
  if (newLayout) {
    $('flow-catalog').replaceChildren(...displayed.flatMap(x=>{
      const names=new Map(x.rows.flat().map(y=>[y.id,y.name]));
      return x.edges.map(y=>tableRow([x.short,names.get(y.from)+' → '+names.get(y.to),y.name,y.detail]));
    }));
  }
  requestAnimationFrame(drawLinks);
}
function stop() {
  clearInterval(playing);
  playing=null;
  $('flow-play').textContent='播放';
  $('flow-play').setAttribute('aria-pressed','false');
}
function changeLayout() {
  stop();
  current=0;
  renderFlow(true);
}
function rebuildFlowLayouts() {
  fillSelect($('flow-layout'),layouts[$('flow-model').value],'id');
  changeLayout();
}
$('flow-model').addEventListener('change',rebuildFlowLayouts);
$('flow-layout').addEventListener('change',changeLayout);
$('flow-tokens').addEventListener('input',()=>{stop();renderFlow(true);});
$('flow-prev').addEventListener('click',()=>{stop();current=Math.max(0,current-1);renderFlow();});
$('flow-next').addEventListener('click',()=>{stop();current=Math.min(displayed.length-1,current+1);renderFlow();});
$('flow-play').addEventListener('click',()=>{
  if (playing) {stop();return;}
  if (current===displayed.length-1) {current=0;renderFlow();}
  $('flow-play').textContent='暂停';
  $('flow-play').setAttribute('aria-pressed','true');
  playing=setInterval(()=>{
    current+=1;
    renderFlow();
    if (current===displayed.length-1) stop();
  },3600);
});
new ResizeObserver(drawLinks).observe($('flow-diagram'));
rebuildFlowLayouts();

const kinds={measured:'运行时实测',checkpoint:'文件头核算',estimate:'估算',unknown:'未测'};
const colors={measured:'#087b83',checkpoint:'#347b5a',estimate:'#8b5e92',unknown:'#c8d4da'};
const memModel=()=>evidence.models[$('mem-model').value];
const memLayout=()=>memModel().layouts[Number($('mem-layout').value)||0];
const isStartup=()=>$('mem-view').value==='startup';
const memRanks=()=>isStartup()?memLayout().startupRanks:memLayout().ranks;
const rankName=rank=>typeof rank.id==='number'||/^\d+$/.test(rank.id)?'GPU '+rank.id:rank.id;
function partColor(item) {
  if (/Graph|图捕获/i.test(item.name)) return '#76508f';
  if (/KV|MLA|索引|缓存池/i.test(item.name)) return '#456aab';
  if (/KDA|SSM|卷积/i.test(item.name)) return '#a25724';
  if (/DSpark|MTP|草稿/i.test(item.name)) return '#347b5a';
  if (/专家|权重|主模型/i.test(item.name)) return '#087b83';
  return colors[item.kind]||colors.unknown;
}
function memoryParts(target,parts,capacity) {
  target.replaceChildren(...parts.map(item=>{
    const amount = make('div',number(item.gib));
    if (Number.isFinite(item.gib) && item.gib>0) {
      const track=make('div',null,'part-track');
      track.setAttribute('aria-hidden','true');
      const bar=make('i');
      bar.style.width=Math.min(100,100*item.gib/capacity)+'%';
      bar.style.background=partColor(item);
      track.append(bar);
      amount.append(track);
    }
    return tableRow([item.name,amount,kinds[item.kind]||item.kind||'—',item.note||'—']);
  }));
}
function setMemoryRank(index) {
  const model=memModel(), layout=memLayout(), rank=memRanks()[index];
  const capacity = model.capacityGiB || 183359/1024;
  const bootGrowth=isStartup()||(layout.measurement||'').includes('阶段');
  $('mem-rank-title').textContent=rankName(rank)+' · '+rank.role;
  $('mem-rank-note').textContent=[rank.note,isStartup()?'逐阶段净增合计':layout.measurement,'各行是独立项目的证据。池预留、加载增量与设备采样可能来自不同阶段。'].filter(Boolean).join(' · ');
  for (const [i,card] of [...$('mem-cards').children].entries()) card.setAttribute('aria-pressed',String(index===i));
  const slots=rank.parts.filter(p=>(p.stack===true||isStartup()) && Number.isFinite(p.gib) && p.gib>0);
  const used=rank.totalGiB;
  const stack=$('mem-stack'), key=$('mem-stack-key');
  stack.replaceChildren();key.replaceChildren();
  const push=(name,v,c)=>{
    const swatch=make('span',null,'dot');
    swatch.style.setProperty('--dot',c);
    const item=make('li',name+' '+number(v)+' GiB');
    item.prepend(swatch);
    key.append(item);
    const segment=make('div');
    segment.style.width=Math.min(100,100*v/capacity)+'%';
    segment.style.background=c;
    stack.append(segment);
  };
  if (Number.isFinite(used)) {
    const covered=slots.reduce((a,x)=>a+x.gib,0);
    if (slots.length && covered<=used) {
      slots.forEach(p=>push(p.name,p.gib,partColor(p)));
      if (covered<used) push('其余已占用',used-covered,colors.unknown);
    } else push(bootGrowth?'已归因启动净增合计':'该测点已用显存',used,colors.measured);
    if (used<capacity) push(bootGrowth?'其余容量未按此口径归因':'未占用或差额',capacity-used,'#e1ebee');
  } else key.append(make('li','暂无可对账的整卡实测，分项保留估算或未测。'));
  $('mem-metrics').replaceChildren(...(rank.metrics||[]).map(item=>{
    const block=make('div');
    block.append(make('dt',item.name),make('dd',item.value));
    return block;
  }));
  memoryParts($('mem-rank-table'),rank.parts,capacity);
}
function renderMemoryCards() {
  const layout=memLayout();
  $('mem-layout-note').textContent=[layout.status,isStartup()?layout.runtimeNote:layout.note,
    isStartup()?layout.runtimeStatus:layout.measurement,
    layout.engramHostTotalGiB?'整组 Engram DRAM 合计 '+number(layout.engramHostTotalGiB)+' GiB。':''].filter(Boolean).join(' · ');
  $('mem-cards').replaceChildren(...memRanks().map((rank,i)=>{
    const b=make('button');
    b.type='button';
    b.append(make('b',rankName(rank)),make('span',rank.role),make('span',Number.isFinite(rank.totalGiB)?number(rank.totalGiB)+' GiB':'暂无整卡实测'));
    b.addEventListener('click',()=>setMemoryRank(i));
    return b;
  }));
  const links=layout.startupEvidenceHref?[{title:'当前布局的启动日志摘录',href:layout.startupEvidenceHref}]:[];
  const list=[...links,...(memModel().sources||[])];
  $('mem-sources').replaceChildren(...list.map(item=>{
    const li=make('li'),a=make('a',item.title);
    a.href=item.href;li.append(a);
    return li;
  }));
  const firstActive=memRanks().findIndex(rank=>rank.parts.length&&rank.totalGiB!==0);
  setMemoryRank(Math.max(0,firstActive));
}
function setMemoryLayout() {
  const layout=memLayout();
  const views=[new Option('设备占用或文件份额','sample')];
  if (layout.startupRanks?.length) views.push(new Option('启动逐阶段净增','startup'));
  $('mem-view').replaceChildren(...views);
  $('mem-view').disabled=views.length===1;
  if (views.length>1) $('mem-view').value='startup';
  renderMemoryCards();
}
function setMemoryModel() {
  const model=memModel();
  fillSelect($('mem-layout'),model.layouts);
  if ($('mem-model').value==='deepseek') {
    const preferred=model.layouts.findIndex(item=>item.name.includes('7 卡')&&item.name.includes('两组'));
    if (preferred>=0) $('mem-layout').value=String(preferred);
  }
  const total=model.categories.reduce((sum,it)=>sum+(it.gib||0),0);
  $('mem-checkpoint-note').textContent=model.checkpointNote||
    '整模型张量体积，与运行时 HBM 的口径不同。已列项目 '+number(total)+' GiB。';
  memoryParts($('mem-categories'),model.categories,total||1);
  setMemoryLayout();
}
$('mem-model').addEventListener('change',setMemoryModel);
$('mem-layout').addEventListener('change',setMemoryLayout);
$('mem-view').addEventListener('change',renderMemoryCards);
setMemoryModel();

function drawBar(parts,max) {
  const bar=make('div',null,'wire-track');
  for (const part of parts) {
    const segment=make('div');
    segment.style.width=Math.min(100,part.value/max*100)+'%';
    segment.style.background=part.color;
    segment.setAttribute('title',part.name+' '+number(part.value));
    bar.append(segment);
  }
  return bar;
}
function drawFirstToken() {
  const stages=[
    {key:'client_to_p_admission_ms',name:'客户端至 P 接单',color:'#899da4'},
    {key:'p_admission_to_schedule_ms',name:'P 排队',color:'#899da4'},
    {key:'p_schedule_to_first_engine_token_ms',name:'P 调度至引擎首 token',color:'#087b83'},
    {key:'p_first_engine_token_to_d_admission_ms',name:'P 返回至 D 接单',color:'#899da4'},
    {key:'d_admission_to_kv_start_ms',name:'D 接单至等待传输',color:'#899da4'},
    {key:'d_scheduler_kv_inflight_ms',name:'D 的 KV 在途',color:'#76508f'},
    {key:'d_ready_to_schedule_ms',name:'D KV 就绪后排队',color:'#899da4'},
    {key:'d_schedule_to_first_engine_token_ms',name:'D 调度至引擎首 token',color:'#247344'},
  ];
  const rows=evidence.stageRows;
  const max=Math.max(1,...rows.map(row=>row.client_ttf_ms));
  const legend=make('div',null,'wire-legend');
  const labels=[...stages.filter(stage=>stage.color!=='#899da4'),{name:'接单、排队、控制和出包差额',color:'#899da4'}];
  for (const item of labels) {
    const label=make('span',item.name);
    const swatch=make('i',null,'dot');
    swatch.style.setProperty('--dot',item.color);
    label.prepend(swatch);legend.append(label);
  }
  $('stage-waterfall').replaceChildren(legend,...rows.map(row=>{
    const parts=stages.map(s=>({name:s.name,color:s.color,value:row[s.key]||0}));
    parts.push({name:'引擎首 token 至客户端首包与采样差额',color:'#899da4',
      value:Math.max(0,row.client_ttf_ms-parts.reduce((sum,p)=>sum+p.value,0))});
    const wrapper=make('div',null,'wire-row');
    const label=(row.condition==='cold'?'冷前缀':'命中复访')+' '+number(row.client_ttf_ms)+' ms';
    const bar=drawBar(parts,max);
    bar.setAttribute('aria-label',parts.map(p=>p.name+' '+number(p.value)+' ms').join('，'));
    wrapper.append(make('div',label,'wire-rank'),bar);
    return wrapper;
  }));
}
drawFirstToken();

const wireData=evidence.probes.filter(item=>item.rows.length);
const wireModel=()=>wireData[Number($('wire-model').value)||0];
const wireCase=()=>wireModel().rows[Number($('wire-case').value)||0];
const wireSum=(device,name)=>device.links.reduce((sum,link)=>sum+(link[name]||0),0);
function wireProbeDetails() {
  const run=wireModel(), row=wireCase(), info=row.linkDelta;
  const device=info.gpu[Number($('wire-rank').value)||0];
  if (!device) {$('wire-links').replaceChildren();return;}
  const state=row.client;
  const byName=(term,scope)=>Object.values(scope)
    .flat().filter(m=>m.name===term).reduce((sum,m)=>sum+m.delta,0);
  const bytes=byName('vllm:nixl_bytes_transferred_sum',{decode:row.metrics.decode||[]});
  const estimatedMiB=byName('sglang:kv_transfer_total_mb_sum',{prefill:row.metrics.prefill||[]});
  const observations=byName('vllm:nixl_bytes_transferred_count',{decode:row.metrics.decode||[]})
    +byName('sglang:kv_transfer_total_mb_count',{prefill:row.metrics.prefill||[]});
  const connector=bytes ? 'Decode 连接器遥测 '+mib(bytes)+'，'+number(observations)+' 条传输记录。':
    (estimatedMiB ? 'SGLang 在进程侧估算 '+number(estimatedMiB)+' MiB，'+number(observations)+' 条记录。' :
      '本次快照内没有读到对应连接器计数增量。');
  $('wire-stats').textContent=state.error ? state.error :
    'Usage '+number(state.input_tokens)+' 入、'+number(state.output_tokens)+' 出。TTFT '+number(state.ttft_ms)+' ms。'+connector+
    ' Usage 前缀命中 '+number(state.usage?.prompt_tokens_details?.cached_tokens)+' token。所选 GPU '+device.index+' 捕获 '+device.links.length+' 个链路。'+(info.lost||info.reset?' 缺失 '+info.lost+' 条，重置 '+info.reset+' 条。':'');
  $('wire-stages').replaceChildren();
  if (row.matchedStages?.prefill) {
    const p=row.matchedStages.prefill;
    const d=row.matchedStages.decode||row.matchedStages['decode-secondary'];
    if (d) {
      const timeline=[
        {name:'P 进入执行',v:p.forward_duration,color:traffic.payload},
        {name:'D 等待 KV',v:d.transfer_duration,color:traffic.control}
      ];
      const maxStage=Math.max(1,...timeline.map(item=>item.v));
      for (const item of timeline) {
        const lane=make('div',null,'wire-row');
        const chart=drawBar([{name:item.name,value:item.v,color:item.color}],maxStage);
        chart.setAttribute('aria-label',item.name+' '+number(item.v)+' ms');
        lane.append(make('div',item.name+' '+number(item.v)+' ms','wire-rank'),chart);
        $('wire-stages').append(lane);
      }
      $('wire-stages').append(make('p','客户端与 P/D 逐请求对账。P 在算时 D 已经等缓存，两个方向的墙钟区间高度重叠，图中按工作角色分别画，长度不能相加。','scope'));
    }
  }
  $('wire-links').replaceChildren(...device.links.map(link=>tableRow(['Link '+link.index,
    number(link.tx==null?null:link.tx/1048576),number(link.rx==null?null:link.rx/1048576)])));
  const max=Math.max(1,...info.gpu.flatMap(g=>[wireSum(g,'tx'),wireSum(g,'rx')]));
  const isGlm=run.model.includes('GLM');
  $('wire-overview').replaceChildren(...info.gpu.map(g=>{
    const role=isGlm?(g.index<2?'Prefill':g.index===2?'空闲卡':'Decode'):(g.index<3?'Prefill':g.index<5?'Decode A':'Decode B');
    const tx=wireSum(g,'tx'), rx=wireSum(g,'rx');
    const row=make('div',null,'wire-row'), bars=make('div',null,'wire-pair');
    bars.append(drawBar([{name:'发送',color:traffic.payload,value:tx}],max),
      drawBar([{name:'接收',color:traffic.control,value:rx}],max),
      make('small','发送 '+mib(tx)+' ｜ 接收 '+mib(rx)));
    row.append(make('div','GPU '+g.index+' · '+role,'wire-rank'),bars);
    return row;
  }));
}
function wireSelectRank() {
  fillSelect($('wire-rank'),wireCase().linkDelta.gpu.map(d=>({name:'GPU '+d.index})));
  wireProbeDetails();
}
function wireSelectCase() {
  const sampled=wireModel().rows;
  const showRound=sampled.some(r=>r.trial>1);
  fillSelect($('wire-case'),sampled.map(d=>({name:(showRound?'第 '+d.trial+' 组 · ':'')+number(d.length)+' 输入 · '+(d.condition==='cold'?'冷前缀':'原样复访')})));
  wireSelectRank();
}
if (wireData.length) {
  $('device-probes').hidden=false;
  fillSelect($('wire-model'),wireData.map(d=>({name:d.model})));
  $('wire-model').addEventListener('change',wireSelectCase);
  $('wire-case').addEventListener('change',wireSelectRank);
  $('wire-rank').addEventListener('change',wireProbeDetails);
  wireSelectCase();
}

$('observation-table').replaceChildren(...evidence.observations.map(row=>{
  const link=make('a',row.source);
  link.href=row.href;
  return tableRow([row.name,link,row.value,row.note]);
}));
$('collection-status').textContent=evidence.status;
