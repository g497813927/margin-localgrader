const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');
const original = fs.readFileSync(require('node:path').join(__dirname, '../grader/static/app.js'), 'utf8').replace(/\r\n/g, '\n');
function setup() {
  const elements = new Map(), windowEvents = new Map();
  let focused;
  class Element {
    constructor(tagName = 'div') { this.tagName = tagName; this.value = ''; this._text = ''; this.hidden = false; this.children = []; this.listeners = new Map(); this.classList = { add(){}, remove(){}, toggle(){} }; this.parentElement = { classList: this.classList }; }
    set id(value) { this._id = value; elements.set(value, this); } get id() { return this._id; }
    set type(value) { if (this.tagName === 'select') throw new TypeError('HTMLSelectElement.type is read-only'); this._type = value; } get type() { return this.tagName === 'select' ? 'select-one' : this._type; }
    set textContent(value) { this._text = String(value); this.children = []; } get textContent() { return this._text + this.children.map(item => item.textContent).join(''); }
    getAttribute(name) { return this.attributes?.[name] ?? null; }
    setAttribute(name,value) { (this.attributes ||= {})[name]=String(value); } removeAttribute(name) { delete (this.attributes ||= {})[name]; if (name === 'src') this.src = ''; } addEventListener(name, fn) { this.listeners.set(name, fn); }
    replaceChildren(...items) { this.children = items; } append(...items) { this.children.push(...items); }
    querySelectorAll(selector) { return this.children.flatMap(item => [(selector.startsWith('.') ? (item.className || '').split(' ').includes(selector.slice(1)) : item.tagName === selector) ? item : null, ...item.querySelectorAll(selector)]).filter(Boolean); }
    get lastElementChild() { return this.children.at(-1) || null; }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    focus() { focused = this; } select() {} click() { return this.listeners.get('click')?.(); } remove() {} scrollIntoView() {} checkValidity() { return true; } setCustomValidity() {}
  }
  const get = id => { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); };
  let pending; const requests = [], timeoutDelays = [];
  const context = vm.createContext({
    document: { getElementById: get, createElement: tag => new Element(tag), querySelector: () => new Element(), querySelectorAll: () => [], body: new Element() },
    window: { addEventListener: (name, fn) => windowEvents.set(name, fn), matchMedia: () => ({ matches: true }), confirm: () => true },
    fetch: (url, options) => new Promise(resolve => { pending = { url, options, resolve }; requests.push(pending); }),
    FormData: class { constructor(){this.values=new Map();} append(key,value){this.values.set(key,value);} get(key){return this.values.get(key);} }, URL, Blob, AbortController, setTimeout:(callback,delay,...args)=>{timeoutDelays.push(delay);return setTimeout(callback,delay,...args);}, clearTimeout, setInterval, clearInterval, crypto: webcrypto
  });
  const code = original.replace('  init();\n})();', '  globalThis.__test = { state, activeRequests, bindEvents, grade, extractFile, prepareVision, analyzeVision, appendVision, clearVision, exportResult, resultCsvRows, refreshTotal, clearSubmission, normalizeRubric, validate, renderSettings, renderPicker, renderResults, init, modelSettings, currentModels, selectedEntries, addModel, moveModel, removeModel, workspaceSnapshot, normalizeWorkspace, applyWorkspace, workspaceAction, refreshRuntimes, runtimeAction, stopRuntimePolling, refreshAutogradeRuntimes, runAutograde, clearAutograde, renderAutogradeControls, selectSubmissionMode, extractProject, renderProjectEntrypoints, runLint, renderCodePreview, runStudentEvidence, renderStudentTests };\n})();');
  vm.runInContext(code, context);
  const test = context.__test;
  test.state.rubric = { title: 'Synthetic rubric', instructions: '', criteria: [{ id: 'c', name: 'Reasoning', description: 'Explain the reasoning clearly.', levels: [{ id:'yes', label:'Demonstrated', description:'', points:9 }, {id:'no',label:'Not demonstrated',description:'',points:0}] }] };
  test.state.models = [configEntry(test,1,{provider:'laya',model:'local-test'}),configEntry(test,2,{provider:'systemone',endpoint:'http://127.0.0.1:1235/v1/systemone',model:'clef-test'})];
  test.state.explanationSettings={enabled:false,model:'qwen38-27b:q4_k_m'};
  test.state.initialized = true;
  const result = {total:9,max_points:9,criteria:[{id:'c',name:'Reasoning',points:9,max_points:9}],rubric:test.state.rubric,submission_name:'Synthetic student',assignment_details:'Synthetic assignment',grading_guidance:'Supportive guidance used for this grade'};
  return { test, get, windowEvents, result, requests, timeoutDelays, pending:()=>pending,
    win: context.window, focused: () => focused };
}
function configEntry(test,index,settings) { return {id:`m${index}`,enabled:true,preset_id:null,settings:test.modelSettings(settings)}; }
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const respond=(request,data,ok=true)=>request.resolve({ok,json:async()=>data});
(async () => {
  // Opening settings is a view change only. Dismissal returns keyboard focus
  // and an in-flight status check must not start a hidden polling loop.
  {
    const {test,get,pending,requests,focused}=setup();
    get('model-settings').hidden=get('explanation-settings').hidden=true;
    test.bindEvents();
    const before=JSON.stringify(test.workspaceSnapshot());
    get('model-settings-toggle').click();
    assert.equal(get('model-settings').hidden,false);
    assert.equal(get('model-settings-toggle').getAttribute('aria-expanded'),'true');
    assert.equal(pending().url,'/api/runtimes');
    get('explanation-settings-toggle').click();
    assert.equal(get('model-settings').hidden,true);
    assert.equal(get('model-settings-toggle').getAttribute('aria-expanded'),'false');
    assert.equal(get('explanation-settings').hidden,false);
    respond(pending(),{services:[]}); await tick();
    assert.ok(!test.state.runtimeTimer);
    get('explanation-settings').listeners.get('keydown')({key:'Escape'});
    assert.equal(get('explanation-settings').hidden,true);
    assert.equal(focused(),get('explanation-settings-toggle'));
    assert.equal(JSON.stringify(test.workspaceSnapshot()),before);
    assert.equal(requests.length,1);
  }
  // Opening with Enter or Space leaves focus on the button, outside the panel.
  for (const panel of ['model-settings', 'explanation-settings']) {
    const {test,get,focused,requests}=setup();
    get('model-settings').hidden=get('explanation-settings').hidden=true;
    test.bindEvents();
    const toggle=get(panel+'-toggle');
    toggle.focus();
    toggle.click();
    const keydown=toggle.listeners.get('keydown');
    keydown({key:'Tab'});
    keydown({key:'Escape',defaultPrevented:true});
    keydown({key:'Escape',isComposing:true});
    assert.equal(get(panel).hidden,false);
    keydown({key:'Escape'});
    assert.equal(get(panel).hidden,true);
    assert.equal(toggle.getAttribute('aria-expanded'),'false');
    assert.equal(focused(),toggle);
    assert.equal(requests.length,panel==='model-settings'?1:0);
    for (const request of requests) respond(request,{services:[]});
    await tick();
    assert.ok(!test.state.runtimeTimer);
  }
  // Aborting a mode change must preserve the current submission.
  {
    const {test,get,win,requests}=setup(); test.bindEvents();
    get('submission-text').value='Synthetic draft';
    win.confirm=()=>false;
    get('mode-project').click();
    assert.equal(test.state.submissionMode,'document');
    assert.equal(get('submission-text').value,'Synthetic draft');
    win.confirm=()=>true;
    get('mode-project').click();
    assert.equal(test.state.submissionMode,'project');
    assert.equal(get('submission-text').value,'');
    assert.equal(get('submission-counts').hidden,true);
    assert.equal(requests.length,0);
  }
  // Empty text does not mean the user has no work in progress.
  for (const kind of ['document','project','visual']) {
    const {test,get,pending,win}=setup(); test.bindEvents();
    const project=kind==='project';
    if(project) test.selectSubmissionMode('project');
    const file={name:project?'sample.zip':kind==='visual'?'chart.png':'sample.pdf',size:100};
    const importing=project?test.extractProject(file):test.extractFile(file,'submission');
    const request=pending();
    let prompts=0;
    const next=project?'document':'project';
    win.confirm=()=>{prompts+=1;return false;};
    test.selectSubmissionMode(next);
    assert.equal(prompts,1,kind);
    assert.notEqual(test.state.submissionMode,next);
    assert.equal(request.options.signal.aborted,false);
    win.confirm=()=>true;
    test.selectSubmissionMode(next);
    assert.equal(test.state.submissionMode,next);
    assert.equal(request.options.signal.aborted,true);
    respond(request,{text:'Late result',files:[],warnings:[]});
    await importing;
    assert.equal(get('submission-text').value,'');
    assert.equal(test.state.documentImport,null);
    assert.equal(test.state.vision.file,null);
    assert.equal(test.state.project.files.length,0);
    assert.equal(get('global-status').hidden,true);
  }
  {
    const {test,get,win}=setup();
    test.state.vision.file={name:'selected.png',size:100};
    win.confirm=()=>false;
    test.selectSubmissionMode('project');
    assert.equal(test.state.vision.file.name,'selected.png');
    assert.equal(test.state.submissionMode,'document');
    assert.equal(get('submission-text').value,'');
  }
  // Rubric imports belong to both workflows. A click or a programmatic switch
  // must not invalidate the import, even when the submission is still blank.
  for (const format of ['json','pdf']) {
    const {test,get,pending,win}=setup(); test.bindEvents();
    let finish;
    const rubric={...test.state.rubric,title:'Incoming rubric'};
    get('rubric-file').files=[{name:'rubric.'+format,size:1500,text:()=>new Promise(resolve=>{finish=resolve;})}];
    const reading=get('rubric-file').listeners.get('change')();
    win.confirm=()=>assert.fail('The shared rubric must finish loading before switching');
    assert.match(get('rubric-import-status').textContent,/Reading/);
    assert.equal(get('mode-project').disabled,true);
    test.selectSubmissionMode('project');
    assert.equal(test.state.submissionMode,'document');
    if(format==='json') finish(JSON.stringify(rubric));
    else respond(pending(),{text:'Imported guidance',warnings:[]});
    await reading;
    assert.equal(get('rubric-import-status').textContent,'');
    assert.equal(get('mode-project').disabled,false);
    get('mode-project').click();
    assert.equal(test.state.submissionMode,'project');
    if(format==='json') assert.equal(test.state.rubric.title,'Incoming rubric');
    else assert.equal(test.state.rubric.instructions,'Imported guidance');
  }
  {
    const {test,get}=setup(); test.bindEvents();
    let finish;
    get('rubric-file').files=[{name:'rubric.json',size:1500,text:()=>new Promise(resolve=>{finish=resolve;})}];
    const reading=get('rubric-file').listeners.get('change')();
    get('rubric-title').listeners.get('input')({target:{value:'Keep this edit'}});
    finish(JSON.stringify({title:'Late import',criteria:[]})); await reading;
    assert.equal(test.state.rubric.title,'Keep this edit');
    assert.match(get('global-status').textContent,/edits were kept/);
    assert.equal(get('mode-project').disabled,false);
  }
  // Keep keyboard focus actionable even when adding another criterion is disabled.
  {
    const {test,get,requests,focused}=setup(); test.bindEvents();
    get('submission-text').value='Synthetic draft';
    const rubric=test.state.rubric;
    rubric.criteria=Array.from({length:34},(_,i)=>({...rubric.criteria[0],id:'item'+i}));
    get('rubric-file').files=[{name:'large.json',size:20000,text:async()=>JSON.stringify(rubric)}];
    await get('rubric-file').listeners.get('change')();
    await test.grade();
    for (const excess of [2,1]) {
      assert.equal(get('criteria-editor').children.length,32+excess);
      const card=get('criteria-editor').children[32];
      assert.equal(card.open,true);
      assert.equal(focused(),card.querySelector('.remove-criterion'));
      assert.equal(get('add-criterion').disabled,true);
      focused().click();
    }
    assert.equal(focused(),get('criteria-editor').lastElementChild.querySelector('.criterion-summary'));
    assert.equal(test.state.rubric.criteria.length,32);
    assert.equal(requests.length,0);
  }
  // Reveal invalid fields even when a criterion was collapsed before grading.
  {
    const {test,get,requests,focused}=setup(); test.bindEvents();
    get('submission-text').value='Synthetic draft';
    get('add-criterion').click();
    const card=get('criteria-editor').lastElementChild;
    assert.equal(card.open,true);
    card.open=false;
    await test.grade();
    const description=card.querySelector('.criterion-description');
    assert.equal(card.open,true);
    assert.equal(focused(),description);
    assert.match(get('global-status').textContent,/Describe what/);
    description.value='Explain a concept.'; description.listeners.get('input')();
    assert.equal(get('global-status').hidden,true);
    assert.equal(requests.length,0);
  }
  // A zero is an explicit instructor score. Unset and invalid inputs stay
  // pending. Shared warnings should appear once without changing the export.
  {
    const {test,get,result,pending,focused}=setup(); test.bindEvents();
    const studentText='Synthetic draft';
    test.state.assignmentDetails='Shared reference';
    test.state.gradingGuidance='Shared guidance';
    get('submission-text').value=studentText;
    const comparison={results:[
      {label:'Model A',ok:true,result:{...result,warnings:['Shared notice','Specific notice']}},
      {label:'Model B',ok:true,result:{...result,warnings:['Shared notice']}}
    ],comparison:[{id:'c',disagrees:false}],warnings:[]};
    const original=JSON.stringify(comparison);
    const grading=test.grade(); respond(pending(),comparison); await grading;
    const content=get('results-content'),progress=get('review-progress');
    assert.equal(get('jump-review').hidden,false);
    assert.equal(focused(),get('results-heading'));
    assert.equal(progress.max,1);
    assert.equal(progress.value,0);
    assert.equal(content.textContent.split('Shared notice').length,2);
    assert.match(content.querySelector('.comparison-total').textContent,/Specific notice/);
    get('next-unscored').click();
    assert.equal(focused(),content.querySelector('.result-card').querySelector('h3'));
    const score=content.querySelector('.review-controls').querySelector('input');
    for (const [value,confirmed] of [['0',true],['10',false],['',false],['5',true]]) {
      score.value=value; score.listeners.get('input')();
      assert.equal(progress.value,Number(confirmed));
      assert.equal(get('next-unscored').hidden,confirmed);
      assert.equal(get('final-total').textContent,confirmed?value:'—');
    }
    assert.equal(JSON.stringify(comparison),original);
    assert.deepEqual(JSON.parse(JSON.stringify(test.exportResult().results)),comparison.results);
    get('review-next').click();
    assert.equal(get('results-section').hidden,true);
    assert.equal(get('jump-review').hidden,true);
    assert.equal(content.children.length,0);
    assert.equal(get('submission-text').value,'');
    assert.equal(focused(),get('submission-text'));
    assert.equal(test.state.assignmentDetails,'Shared reference');
    assert.equal(test.state.gradingGuidance,'Shared guidance');
    assert.equal(test.state.rubric.title,'Synthetic rubric');
  }
  // A subset may report the same caveat even when the other models do not.
  {
    const {test,get,result}=setup();
    const entries=[
      {label:'Model A',ok:true,result:{...result,warnings:['Subset warning','Subset warning','One-off','One-off']}},
      {label:'Model B',ok:false,error:'Unavailable'},
      {label:'Model C',ok:true,result:{...result,warnings:['Different warning']}},
      {label:'Model D',ok:true,result:{...result,warnings:['Subset warning']}},
    ];
    const original=JSON.stringify(entries);
    test.state.result=result;
    test.state.comparison={results:entries,comparison:[{id:'c',disagrees:false}]};
    test.renderResults();
    const content=get('results-content'), cards=content.querySelectorAll('.comparison-total');
    assert.equal(content.querySelectorAll('.shared-model-warning').length,1);
    assert.equal(content.querySelector('.warning-sources').textContent,'Reported by Model A, Model D');
    assert.equal(content.textContent.split('Subset warning').length,2);
    assert.equal(cards[0].querySelectorAll('.model-warning').length,1);
    assert.equal(cards[0].querySelector('.model-warning').textContent,'One-off');
    assert.match(cards[1].textContent,/Unavailable/);
    assert.equal(cards[2].querySelector('.model-warning').textContent,'Different warning');
    assert.equal(JSON.stringify(entries),original);
  }
  // Clearing the shared server cache is independent of form inputs and scores.
  {
    const {test,get,result,pending,requests}=setup(); test.bindEvents();
    test.state.result=result; test.state.overrides={c:{points:7,note:'Synthetic review note'}};
    test.state.assignmentDetails='Synthetic assignment'; get('assignment-details').value=test.state.assignmentDetails;
    get('submission-text').value='Synthetic submission'; get('grading-guidance').value='Synthetic policy';
    const prior=JSON.stringify([test.state.rubric,test.state.result,test.state.overrides,test.state.revision]);
    get('assignment-cache-panel').open=true;
    const reading=get('assignment-cache-panel').listeners.get('toggle')(), read=pending();
    assert.equal(read.url,'/api/assignment-cache'); assert.equal(read.options.body,undefined);
    const clear=get('clear-assignment-cache'), clearing=clear.click();
    assert.equal(clear.disabled,true); assert.equal(pending().url,'/api/assignment-cache/clear');
    assert.deepEqual(JSON.parse(pending().options.body),{}); assert.equal(pending().options.method,'POST');
    await clear.click(); assert.equal(requests.length,2);
    respond(pending(),{populated:false}); await clearing; assert.equal(clear.disabled,false);
    respond(read,{populated:true}); await reading;
    assert.match(get('assignment-cache-status').textContent,/cache cleared/i,'An old GET must not overwrite a successful clear');
    for (const [data,ok] of [[{error:'Server unavailable'},false],[{populated:true},true],[{},true]]) {
      const trying=clear.click(); respond(pending(),data,ok); await trying;
      assert.match(get('assignment-cache-status').textContent,/Could not confirm/); assert.equal(clear.disabled,false);
    }
    assert.equal(get('assignment-details').value,'Synthetic assignment'); assert.equal(get('submission-text').value,'Synthetic submission');
    assert.equal(get('grading-guidance').value,'Synthetic policy'); assert.equal(test.state.assignmentDetails,'Synthetic assignment');
    assert.equal(JSON.stringify([test.state.rubric,test.state.result,test.state.overrides,test.state.revision]),prior);
    test.clearSubmission();
    assert.equal(requests.length,5,'Moving to the next student does not clear shared assignment context');
  }
  {
    const {test,get,pending}=setup(); test.bindEvents();
    const panel=get('assignment-cache-panel'); panel.open=true;
    const show=panel.listeners.get('toggle')();
    respond(pending(),{populated:true,prepared_populated:false,startlux_populated:true}); await show;
    assert.match(get('assignment-cache-status').textContent,/StartLux has an instructor prefix/);
    const unknown=panel.listeners.get('toggle')();
    respond(pending(),{populated:true,prepared_populated:true,startlux_populated:null}); await unknown;
    assert.match(get('assignment-cache-status').textContent,/prefix status is unavailable/);
    const clearing=get('clear-assignment-cache').click();
    respond(pending(),{populated:false,prepared_populated:false,startlux_populated:false}); await clearing;
    assert.match(get('assignment-cache-status').textContent,/StartLux prefix were cleared/);
  }
  // An instructor can request an individual advisory review after inspecting its scores.
  {
    const {test,get,result,pending,requests}=setup(); test.bindEvents(); test.state.explanationSettings.enabled=true;
    get('submission-text').value='Synthetic student evidence.'; get('explanation-timing').value='on-request';
    const entries=test.currentModels().map((settings,index)=>({ok:true,label:'Local '+index,result:{...result,...settings,
      criteria:[{...result.criteria[0],level_id:index?'no':'yes',points:index?0:9}],total:index?0:9}}));
    const comparison={results:entries,comparison:[{id:'c',disagrees:true,comparison_receipt:'signed-local-comparison'}],warnings:[]};
    const grade=test.grade(); respond(pending(),comparison); await grade;
    assert.deepEqual(requests.map(request=>request.url),['/api/compare']);
    const content=get('results-content'), action=content.querySelector('.request-explanation');
    assert.equal(action.textContent,'Request local explanation'); assert.equal(test.state.explanations[0].status,'ready');
    const instructor=content.querySelector('input'); instructor.value='8'; instructor.listeners.get('input')();
    get('explanation-timing').value='automatic';
    action.click(); action.click(); await tick(); assert.equal(requests.length,2); assert.equal(pending().url,'/api/explain');
    const body=JSON.parse(pending().options.body); assert.equal(body.comparison_receipt,'signed-local-comparison');
    assert.equal(body.criterion_id,'c'); assert.equal(body.text,'Synthetic student evidence.');
    assert.deepEqual(body.decisions.map(row=>row.points),[9,0]);
    respond(pending(),{status:'ok',mode:'disagreement',verdict:'uncertain',explanation:'Synthetic advisory review.',evidence:[]}); await tick();
    assert.equal(test.state.overrides.c.points,8); assert.deepEqual(entries.map(entry=>entry.result.criteria[0].points),[9,0]);
    const automatic=test.grade(); respond(pending(),comparison); await automatic;
    assert.equal(pending().url,'/api/explain'); respond(pending(),{status:'ok',explanation:'Automatic review.',evidence:[]}); await tick();
    get('explanation-timing').value='on-request';
    const withoutReceipt=test.grade(); respond(pending(),{...comparison,comparison:[{id:'c',disagrees:true}]}); await withoutReceipt;
    assert.equal(test.state.explanations[0].status,'ineligible'); assert.equal(content.querySelector('.request-explanation'),null);
  }
  {
    const {test,get,pending,requests,result}=setup(); test.selectSubmissionMode('project');
    test.state.project.files=[{path:'src/main.py',text:'def add(a,b): return a+b'},{path:'tests/test_main.py',text:'import unittest'}];
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'python',label:'Python',extensions:['.py'],installed:true,lint_installed:true,student_tests_installed:true,student_coverage_supported:true}];
    get('autograde-runtime').value='python';get('autograde-timeout').value='15';get('student-timeout').value='15';get('submission-code').checked=true;get('submission-text').value='project';get('autograde-tests').value='assert True';test.bindEvents();
    test.renderStudentTests();test.state.result=result;test.state.overrides={c:7};
    const before=JSON.stringify([test.state.result,test.state.overrides]);
    assert.deepEqual([...test.state.student.selected],['tests/test_main.py']);
    get('student-coverage-collect').checked=true;
    const running=test.runStudentEvidence();const payload=JSON.parse(pending().options.body);
    assert.equal(pending().url,'/api/autograde/student-tests');assert.deepEqual(payload.test_paths,['tests/test_main.py']);assert.equal(payload.collect_coverage,true);assert.equal(payload.project_files.length,2);
    const studentRequest=pending(), studentEpoch=test.state.student.epoch;
    get('autograde-tests').value='assert 1 == 1';get('autograde-tests').listeners.get('input')();
    assert.equal(studentRequest.options.signal.aborted,false,'Instructor edits do not cancel a student run');
    assert.equal(test.state.student.epoch,studentEpoch);assert.equal(test.state.student.busy,true);
    await test.runLint();await test.runAutograde();assert.equal(requests.length,1,'Student tests exclude concurrent local checks');
    respond(pending(),{status:'passed',exit_code:0,stdout:'<script>not html</script>',stderr:'',advisory_only:true});await running;
    assert.match(get('student-tests-output').textContent,/<script>not html<\/script>/);assert.equal(get('student-tests-output').children.length,0);
    assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before,'Student tests preserve grading');
    const testOutput=get('student-tests-output').textContent, testResult=test.state.student.result;
    const coverage=test.runStudentEvidence(true);assert.equal(pending().url,'/api/autograde/coverage');
    assert.equal(get('student-tests-output').textContent,testOutput,'Reading submitted reports preserves fresh execution output');
    assert.equal(test.state.student.result,testResult);
    respond(pending(),{advisory_only:true,reports:[{path:'coverage.xml',format:'Cobertura',line_covered:1,line_total:2,line_percent:50,branch_covered:null,branch_total:null,branch_percent:null}],warnings:[]});await coverage;
    assert.match(get('student-coverage-output').textContent,/student-supplied, unverified/);assert.match(get('student-coverage-output').textContent,/1\/2 \(50%\)/);assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before);
    const reportOutput=get('student-coverage-output').textContent, reportResult=test.state.student.coverageResult;
    get('autograde-entrypoint').value='src/main.py';
    const instructor=test.runAutograde();const instructorRequest=pending();
    assert.equal(instructorRequest.url,'/api/autograde/run');
    assert.equal(get('student-tests-output').textContent,testOutput);assert.equal(get('student-coverage-output').textContent,reportOutput);
    respond(instructorRequest,{status:'passed',exit_code:0,stdout:'instructor result',stderr:'',timed_out:false,truncated:false,advisory_only:true});await instructor;
    assert.equal(test.state.student.result,testResult);assert.equal(test.state.student.coverageResult,reportResult);
    const stale=test.runStudentEvidence();const request=pending();
    assert.equal(get('student-coverage-output').textContent,reportOutput,'Refreshing tests preserves the submitted report');
    test.clearSubmission();
    assert.equal(request.options.signal.aborted,true);respond(request,{status:'passed',stdout:'stale',stderr:'',advisory_only:true});await stale;
    assert.equal(get('student-tests-output').textContent,'');assert.equal(test.state.student.selected.size,0);
  }
  // Runtime and test inputs invalidate only the evidence they actually change.
  for (const field of ['student-timeout','student-coverage-collect','autograde-runtime']) {
    const {test,get,pending}=setup();test.selectSubmissionMode('project');test.bindEvents();
    test.state.project.files=[{path:'test_main.py',text:'import unittest'}];
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'python',label:'Python',extensions:['.py'],installed:true,student_tests_installed:true,student_coverage_supported:true}];
    get('autograde-runtime').value='python';get('student-timeout').value='15';test.renderStudentTests();
    const running=test.runStudentEvidence(), request=pending();
    get(field).listeners.get(field==='student-timeout'?'input':'change')();
    assert.equal(request.options.signal.aborted,true,field+' invalidates a running test');
    respond(request,{status:'passed',stdout:'stale',stderr:'',advisory_only:true});await running;
    assert.equal(get('student-tests-output').textContent,'');
  }
  {
    const {test,get,pending}=setup();test.selectSubmissionMode('project');test.bindEvents();
    test.state.project.files=[{path:'coverage.xml',text:'<coverage/>'}];get('student-timeout').value='15';
    const reading=test.runStudentEvidence(true), request=pending();
    get('student-timeout').value='20';get('student-timeout').listeners.get('input')();
    assert.equal(request.options.signal.aborted,false,'Changing test timeout cannot cancel an independent report read');
    assert.equal(test.state.student.busy,true);
    respond(request,{reports:[],warnings:['No report data'],advisory_only:true});await reading;
    assert.match(get('student-coverage-output').textContent,/No report data/);
  }
  {
    const {test,get}=setup();test.selectSubmissionMode('project');
    test.state.project.files=['Contest.java','Latest.java','MathTest.java','MathTests.java','TestMath.java','helper_test.java'].map(path=>({path,text:'class Fixture {}'}));
    test.state.autograde.runtimes=[{id:'java',extensions:['.java'],student_tests_installed:true}];get('autograde-runtime').value='java';
    test.renderStudentTests();
    assert.deepEqual([...test.state.student.selected],['MathTest.java','MathTests.java','TestMath.java','helper_test.java']);
  }
  for (const [runtime,extensions] of [['python',['.py']],['node',['.js','.mjs','.cjs']],['java',['.java']],['c',['.c']],['cpp',['.cpp']]]) {
    const {test,get}=setup();test.selectSubmissionMode('project');
    const suffixes=['c','cpp'].includes(runtime)?['.sh']:extensions;
    const accepted=suffixes.map(ext=>'test_value'+ext);
    const rejected=suffixes.map(ext=>'test_upper'+ext.toUpperCase());
    test.state.project.files=[...accepted,...rejected].map(path=>({path,text:'synthetic'}));
    test.state.autograde.runtimes=[{id:runtime,extensions,installed:true,student_tests_installed:true}];get('autograde-runtime').value=runtime;
    test.state.student.selected=new Set(rejected);
    test.renderStudentTests();
    assert.deepEqual([...test.state.student.selected],accepted,'Only canonical lowercase test suffixes are selectable');
    assert.deepEqual(get('student-test-files').querySelectorAll('input').map(input=>input.value),accepted);
    assert.match(get('student-tests-help').textContent,/lowercase extensions/);
  }
  for (const timeout of ['-100', '120', '']) {
    const {test,get,pending,timeoutDelays}=setup();test.selectSubmissionMode('project');
    test.state.project.files=[{path:'coverage.xml',text:'<coverage/>'}];get('student-timeout').value=timeout;
    const reading=test.runStudentEvidence(true);
    assert.equal(timeoutDelays.at(-1),30000,'Importing reports has its own bounded timeout, independent of execution settings');
    assert.equal(pending().url,'/api/autograde/coverage');
    respond(pending(),{reports:[],warnings:[],advisory_only:true});await reading;
    assert.match(get('student-coverage-output').textContent,/No supported coverage reports/);
  }
  for (const runner of ['maven','gradle']) {
    const {test,get,pending,requests,result}=setup();test.selectSubmissionMode('project');test.bindEvents();
    const manifest=runner==='maven'?'pom.xml':'build.gradle.kts';
    test.state.project.files=[{path:'nested/'+manifest,text:'synthetic build'},{path:'nested/src/Calc.java',text:'class Calc {}'},{path:'nested/test/CalcTest.java',text:'class CalcTest {}'}];
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',extensions:['.java'],student_tests_installed:true,student_coverage_supported:true,build_runners:[{id:runner,label:runner,image:'local-test-image',installed:true}]}];
    get('autograde-runtime').value='java';get('student-java-runner').value=runner;get('student-java-runner').listeners.get('change')();
    assert.equal(get('student-timeout').value,'60');assert.equal(get('student-timeout').max,'120');
    assert.equal(get('student-build-root').value,'nested');assert.equal(get('student-test-selection').hidden,true);
    test.state.result=result;test.state.overrides={c:8};const before=JSON.stringify([test.state.result,test.state.overrides]);
    get('student-coverage-collect').checked=true;const running=test.runStudentEvidence();const body=JSON.parse(pending().options.body);
    assert.deepEqual(body.test_paths,[]);assert.equal(body.java_runner,runner);assert.equal(body.build_root,'nested');assert.equal(body.timeout_seconds,60);
    respond(pending(),{status:'passed',build_note:'Missing dependencies require a separate, approved setup rebuild.',stdout:'offline build result',stderr:'',advisory_only:true});await running;
    assert.match(get('student-tests-output').textContent,/Missing dependencies require a separate, approved setup rebuild/);
    assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before);
    get('student-timeout').value='121';await test.runStudentEvidence();assert.equal(requests.length,1,'Build timeout is bounded');
    test.state.autograde.runtimes[0].build_runners[0].installed=false;test.renderAutogradeControls();assert.equal(get('student-tests-run').disabled,true);
  }
  {
    const {test,get,pending}=setup();test.selectSubmissionMode('project');test.bindEvents();
    test.state.project.files=[{path:'settings.gradle.kts',text:'include("app")'},{path:'app/build.gradle',text:'plugins { id "java" }'},{path:'app/settings.gradle',text:'rootProject.name = "app"'}];
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',extensions:['.java'],student_tests_installed:false,build_runners:[{id:'gradle',image:'margin-student-gradle:1',installed:true}]}];
    get('autograde-runtime').value='java';get('student-java-runner').value='gradle';get('student-java-runner').listeners.get('change')();
    assert.deepEqual(get('student-build-root').children.map(option=>option.value),['.','app'],'Settings-only roots are included and duplicate roots appear once');
    assert.equal(get('student-build-root').children[0].textContent,'Project root');
    assert.equal(get('student-tests-run').disabled,false,'The Gradle image can run without the direct JUnit image');
    const running=test.runStudentEvidence();assert.equal(JSON.parse(pending().options.body).build_root,'.');
    respond(pending(),{status:'passed',stdout:'multi-project test suite',stderr:'',advisory_only:true});await running;
  }
  {
    const {test,get}=setup();
    test.state.appleFmSupported=false;
    test.state.explanationSettings={enabled:true,provider:'apple_fm',model:'local:tag',apple_fm_endpoint:'http://127.0.0.1:1976'};
    test.renderSettings();
    assert.equal(get('apple-fm-fields').hidden,true);
    assert.deepEqual(get('explanation-provider').children.map(option=>option.value),['auto','ollama']);
    assert.equal(test.state.explanationSettings.provider,'auto','A Mac workspace stays usable on Windows/Linux');
    assert.equal(get('ollama-explanation-field').hidden,false);
    assert.equal(get('explanation-provider-summary').textContent,'Ollama · local only');
  }
  {
    const {test,get,pending,requests}=setup();
    test.state.appleFmSupported=true;
    const legacy=test.workspaceSnapshot();
    assert.equal(legacy.explanation_settings.provider,'auto');
    assert.equal(legacy.explanation_settings.apple_fm_endpoint,'http://127.0.0.1:1976');
    test.renderSettings();test.bindEvents();
    get('explanation-provider').value='apple_fm';get('explanation-provider').listeners.get('change')();
    assert.equal(test.state.explanationSettings.provider,'apple_fm');
    assert.equal(get('ollama-explanation-field').hidden,true);
    assert.equal(get('apple-fm-fields').hidden,false);
    get('apple-fm-endpoint').value='http://127.0.0.1:1977';get('apple-fm-endpoint').listeners.get('input')();
    const saved=test.workspaceSnapshot();
    assert.equal(saved.explanation_settings.apple_fm_endpoint,'http://127.0.0.1:1977');
    const checking=get('check-apple-fm').listeners.get('click')();
    assert.equal(pending().url,'/api/explanation/check');
    assert.deepEqual(Object.keys(JSON.parse(pending().options.body)).sort(),['apple_fm_endpoint','enabled','model','provider']);
    respond(pending(),{ready:true,message:'Local Apple server is ready.'});await checking;
    assert.equal(get('apple-fm-status').textContent,'Local Apple server is ready.');
    assert.equal(requests.length,1,'Only an explicit status check connects; no auto-start or inference');
    test.applyWorkspace(saved);assert.equal(test.state.explanationSettings.provider,'apple_fm');
    get('explanation-provider').value='ollama';get('explanation-provider').listeners.get('change')();
    assert.equal(get('apple-fm-fields').hidden,true);assert.equal(get('ollama-explanation-field').hidden,false);
    for (const endpoint of ['http://0.0.0.0:1976','http://example.com:1976','http://127.0.0.1:1976/v1','http://user@127.0.0.1:1976','http://127.0.0.1:0']) {
      assert.throws(()=>test.normalizeWorkspace({...saved,explanation_settings:{...saved.explanation_settings,apple_fm_endpoint:endpoint}}));
    }
  }
  {
    const {test,get}=setup();
    test.renderSettings();
    assert.equal(get('provider-summary').textContent,'2 enabled · 2 configured');
    get('model-m2').value='custom-startlux'; get('model-m2').listeners.get('input')();
    assert.equal(test.state.models[1].settings.model,'custom-startlux');
    get('provider-m1').value='systemone';get('provider-m1').listeners.get('change')();
    assert.equal(test.state.models[0].settings.provider,'systemone');
    const html=fs.readFileSync(require('node:path').join(__dirname,'../grader/static/index.html'),'utf8');
    assert.doesNotMatch(html,/Model B · Clef|Clef local endpoint|Clef model identifier/);
    assert.match(original,/System One · local decision server/);
    assert.match(html,/Find a local decision model/);
    assert.doesNotMatch(html + original,/CS2|first-year|Try a sample|sample-essay|const SAMPLE|A university is considering software/,'The public UI contains no course policy or sample essay flow');
    assert.match(html, /id="guidance-state" class="optional">Optional</);
    assert.doesNotMatch(html, /<textarea id="grading-guidance"[^>]*(?:readonly|disabled)/);
    assert.doesNotMatch(html,/id="model-card-[abcd]"/);
    const guidanceDetails=html.match(/<details\b([^>]*)>\s*<summary>Instructor grading guidance[\s\S]*?<\/details>/);
    assert.ok(guidanceDetails,'Instructor guidance remains in a native expandable details section');
    assert.doesNotMatch(guidanceDetails[1],/\bopen(?:\s|=|$)/,'Guidance is collapsed by default');
    assert.match(guidanceDetails[0],/<textarea id="grading-guidance"/,'Collapsed content retains the active guidance field');
  }
  // The generic app starts blank, accepts a user-built rubric, and resets to blank again.
  {
    const {test,get,requests,pending}=setup();
    const blank={title:'',instructions:'',criteria:[]};
    const defaults={rubric:blank,grading_guidance:'',comparison_models:test.currentModels(),explanation_settings:test.state.explanationSettings};
    const workspace={schema_version:1,models:test.state.models,explanation_settings:test.state.explanationSettings};
    get('submission-text').value='Autofill must clear';get('grading-guidance').value='Old guidance';get('assignment-details').value='Old assignment';
    const initializing=test.init();
    respond(requests.find(request=>request.url==='/api/defaults'),defaults);
    respond(requests.find(request=>request.url==='/api/model-catalog'),{models:[]});
    respond(requests.find(request=>request.url==='/api/workspace'),{workspace,saved:false});await initializing;
    assert.equal(test.state.initialized,true);
    assert.deepEqual(JSON.parse(JSON.stringify(test.state.rubric)),blank);
    assert.deepEqual(JSON.parse(JSON.stringify(test.normalizeRubric({criteria:[]}))),blank,'Missing titles stay blank too');
    for(const id of ['rubric-title','rubric-instructions','assignment-details','grading-guidance','submission-text']) assert.equal(get(id).value,'',id+' starts blank');
    assert.equal(get('assignment-char-count').textContent,'0 / 200,000 characters');
    assert.equal(get('assignment-details').getAttribute('aria-invalid'),'false');
    assert.equal(test.state.gradingGuidance,'');assert.equal(get('rubric-empty').hidden,false);assert.equal(get('criteria-editor').children.length,0);assert.equal(get('rubric-total').textContent,'0 points');
    get('submission-text').value='A synthetic response to a user-defined task.';
    const initialRequests=requests.length;await test.grade();assert.equal(requests.length,initialRequests,'An empty rubric sends no grading request');assert.match(get('global-status').textContent,/Give your rubric a title/);
    get('rubric-title').value='My custom rubric';get('rubric-title').listeners.get('input')({target:get('rubric-title')});
    await test.grade();assert.equal(requests.length,initialRequests);assert.match(get('global-status').textContent,/between 1 and 32 criteria/);
    get('add-criterion').listeners.get('click')();
    assert.equal(test.state.rubric.criteria.length,1);assert.equal(get('rubric-empty').hidden,true);
    const editor=get('criteria-editor'),name=editor.querySelector('.criterion-name'),description=editor.querySelector('.criterion-description');
    name.value='Clarity';name.listeners.get('input')();description.value='The response explains its reasoning in understandable terms.';description.listeners.get('input')();
    const points=editor.querySelector('.level-points');points.value='10';points.listeners.get('input')();
    assert.doesNotThrow(()=>test.validate(),'The Add a criterion workflow can create a valid rubric');
    assert.equal(get('rubric-total').textContent,'10 points');
    get('rubric-instructions').value='Apply the listed levels.';get('rubric-instructions').listeners.get('input')({target:get('rubric-instructions')});
    get('grading-guidance').value='Optional user instructions';get('grading-guidance').listeners.get('input')({target:get('grading-guidance')});
    const built=JSON.parse(JSON.stringify(test.state.rubric));
    const grading=test.grade(),payload=JSON.parse(pending().options.body);assert.deepEqual(payload.rubric,built);assert.equal(payload.grading_guidance,'Optional user instructions');
    const criterion=built.criteria[0];
    const result={total:10,max_points:10,rubric:built,submission_name:'Synthetic response',assignment_details:'',grading_guidance:payload.grading_guidance,criteria:[{id:criterion.id,name:criterion.name,points:10,max_points:10,level_id:criterion.levels[0].id,level_label:criterion.levels[0].label,confidence:0.9,probabilities:[]}]};
    respond(pending(),{results:payload.models.map(model=>({label:model.model,ok:true,result})),comparison:[]});await grading;
    assert.equal(test.exportResult().rubric.title,'My custom rubric');
    get('forget-workspace').listeners.get('click')();
    assert.deepEqual(JSON.parse(JSON.stringify(test.state.rubric)),blank);assert.equal(test.state.gradingGuidance,'');
    assert.equal(get('rubric-title').value,'');assert.equal(get('rubric-instructions').value,'');assert.equal(get('grading-guidance').value,'');assert.equal(get('rubric-empty').hidden,false);assert.equal(test.state.result,null);
    get('rubric-file').files=[{name:'my-rubric.json',size:1000,text:async()=>JSON.stringify(built)}];await get('rubric-file').listeners.get('change')();
    assert.deepEqual(JSON.parse(JSON.stringify(test.state.rubric)),built,'JSON import still restores user-authored criteria');assert.equal(get('rubric-empty').hidden,true);
    get('criteria-editor').querySelector('.criterion-head').querySelector('button').listeners.get('click')();
    assert.equal(test.state.rubric.criteria.length,0);assert.equal(get('rubric-empty').hidden,false,'Removing the final criterion restores the empty-rubric guidance');
    assert.equal(requests.length,initialRequests+1,'Reset, editing, and rubric import never save or grade automatically');
  }
  {
    const {test,get,result} = setup();
    test.state.result=result; test.state.comparison={results:[{ok:true,label:'A',result},{ok:false,label:'B',error:'offline'}],comparison:[]};
    test.state.overrides={c:{points:null,note:''}};
    const incomplete=test.exportResult();
    assert.equal(incomplete.review.total,null); assert.equal(incomplete.review.percentage,null);
    assert.equal(incomplete.review.criteria[0].final_points,null); assert.equal(incomplete.review.status,'incomplete');
    assert.equal(incomplete.assignment_details,'Synthetic assignment');
    assert.equal(incomplete.grading_guidance,'Supportive guidance used for this grade');
    const rows=test.resultCsvRows(incomplete), guidanceColumn=rows[0].indexOf('Instructor grading guidance');
    assert.ok(guidanceColumn >= 0);
    assert.ok(rows.slice(1).every(row=>row[guidanceColumn] === incomplete.grading_guidance));
    test.refreshTotal(); assert.equal(get('final-total').textContent,'—');
    test.state.overrides.c.points=0;
    const confirmed=test.exportResult(); assert.equal(confirmed.review.total,0); assert.equal(confirmed.review.percentage,0); assert.equal(confirmed.review.status,'instructor_confirmed');
    test.state.assignmentDetails='Keep assignment'; test.state.gradingGuidance='Keep course guidance'; get('grading-guidance').value='Keep course guidance'; get('submission-text').value='Synthetic student text';get('submission-name').value='Synthetic student';
    assert.equal(test.exportResult().grading_guidance,result.grading_guidance,'Export uses the evaluated guidance snapshot');
    test.clearSubmission();assert.equal(test.state.result,null);assert.equal(get('submission-text').value,'');assert.equal(test.state.assignmentDetails,'Keep assignment');
    assert.equal(test.state.gradingGuidance,'Keep course guidance');assert.equal(get('grading-guidance').value,'Keep course guidance');
  }
  {
    const {test,get,requests}=setup();
    const defaults={rubric:test.state.rubric,comparison_models:[...test.currentModels(),test.modelSettings({provider:'systemone',endpoint:'http://127.0.0.1:1236/v1/systemone',model:'startlux-test'}),test.modelSettings({provider:'systemone',endpoint:'http://127.0.0.1:1238/v1/systemone',model:'d3-test'})],grading_guidance:'Optional grading guidance from the server',explanation_settings:{enabled:true,model:'qwen38-27b:q4_k_m'}};
    const catalog={models:defaults.comparison_models.map((settings,index)=>({id:['laya','clef','startlux','d3'][index],name:settings.model,description:'Local preset',settings}))};
    const saved={schema_version:1,models:[configEntry(test,1,{provider:'laya',model:'saved-custom-path'})],explanation_settings:{enabled:true,model:'deepseek-r1:70b'}};
    const initializing=test.init();
    respond(requests.find(r=>r.url==='/api/defaults'),defaults);respond(requests.find(r=>r.url==='/api/model-catalog'),catalog);respond(requests.find(r=>r.url==='/api/workspace'),{workspace:saved,saved:true});
    await initializing;
    assert.equal(test.state.gradingGuidance,defaults.grading_guidance);
    assert.equal(test.state.models.length,1);assert.equal(test.state.models[0].settings.model,'saved-custom-path');
    assert.equal(test.state.explanationSettings.model,'deepseek-r1:70b','Explicitly saved custom model takes precedence');
    assert.equal(get('explanation-model').value,'deepseek-r1:70b');
    test.clearSubmission();assert.equal(test.state.explanationSettings.model,'deepseek-r1:70b');
    assert.equal(test.state.defaults.explanationSettings.model,'qwen38-27b:q4_k_m','Reset uses server defaults');
    get('forget-workspace').listeners.get('click')();
    assert.equal(test.state.models.length,4);assert.equal(test.state.models[2].settings.model,'startlux-test');assert.equal(test.state.models[3].settings.model,'d3-test');
    assert.equal(test.state.explanationSettings.model,'qwen38-27b:q4_k_m');
    assert.equal(test.state.gradingGuidance,'');assert.equal(test.state.assignmentDetails,'');assert.equal(test.state.result,null);
    assert.equal(get('assignment-char-count').textContent,'0 / 200,000 characters');
    assert.equal(requests.length,3,'Reset never overwrites the saved file');
    assert.throws(()=>test.exportResult(),/Compare a submission/);
  }

  // Optional Vega can be discovered and managed without changing the four defaults.
  {
    const {test,get,requests,pending}=setup();
    const defaults={rubric:{title:'',instructions:'',criteria:[]},grading_guidance:'',comparison_models:[...test.currentModels(),test.modelSettings({provider:'systemone',endpoint:'http://127.0.0.1:1236/v1/systemone',model:'startlux-test'}),test.modelSettings({provider:'systemone',endpoint:'http://127.0.0.1:1238/v1/systemone',model:'d3-test'})],explanation_settings:test.state.explanationSettings};
    const classic=['laya','clef','startlux','d3'];
    const vega={id:'vega',name:'Laya / Vega',description:'Optional local decision model',service_id:'vega',settings:test.modelSettings({provider:'systemone',endpoint:'http://127.0.0.1:1239/v1/systemone',model:'laya-vega',display_name:'Laya / Vega'})};
    const catalog={models:[...defaults.comparison_models.map((settings,index)=>({id:classic[index],name:settings.model,description:'Local preset',settings})),vega]};
    const workspace={schema_version:1,models:defaults.comparison_models.map((settings,index)=>({id:'default-'+index,enabled:true,preset_id:classic[index],settings})),explanation_settings:test.state.explanationSettings};
    const initializing=test.init();
    respond(requests.find(r=>r.url==='/api/defaults'),defaults);respond(requests.find(r=>r.url==='/api/model-catalog'),catalog);respond(requests.find(r=>r.url==='/api/workspace'),{workspace,saved:false});await initializing;
    assert.equal(test.state.catalog.length,5);assert.equal(test.state.models.length,4);
    assert.deepEqual(Array.from(test.state.models,entry=>entry.preset_id),classic);
    get('model-search').value='vega';get('model-search').listeners.get('input')();
    assert.equal(get('model-search-results').children.length,1);assert.match(get('model-search-results').textContent,/Laya \/ Vega/);
    get('model-search-results').querySelector('button').click();
    assert.equal(test.state.models.length,5);assert.equal(test.state.models.at(-1).preset_id,'vega');
    const snapshot=JSON.parse(JSON.stringify(test.workspaceSnapshot()));
    const saving=test.workspaceAction('save');
    assert.equal(pending().options.method,'PUT');assert.equal(JSON.parse(pending().options.body).models.at(-1).preset_id,'vega');
    respond(pending(),{workspace:snapshot,saved:true});await saving;
    test.removeModel(test.state.models.at(-1).id);
    const importing=test.workspaceAction('import',{size:1000,text:async()=>JSON.stringify(snapshot)});await tick();
    assert.equal(pending().url,'/api/workspace/validate');respond(pending(),{workspace:snapshot});await importing;
    assert.equal(test.state.models.length,5);assert.equal(test.state.models.at(-1).settings.endpoint,'http://127.0.0.1:1239/v1/systemone');
    const services=['clef','startlux','d3','ollama','vega'].map(id=>({id,name:id==='vega'?'Laya / Vega':id,status:'stopped',ready:false,owned:false,can_start:true,can_stop:false}));
    const checking=test.refreshRuntimes();respond(pending(),{services:[...services,{id:'unknown',name:'Unrecognized server'}]});await checking;
    assert.equal(test.state.services.length,5);assert.equal(get('runtime-list').children.length,5);assert.equal(get('start-runtime-vega').disabled,false);
    const starting=get('start-runtime-vega').click();assert.equal(pending().url,'/api/runtimes/vega/start');
    const running={...services.at(-1),status:'running',ready:true,owned:true,can_start:false,can_stop:true};
    respond(pending(),{service:running});await starting;
    assert.equal(pending().url,'/api/runtimes');respond(pending(),{services:[...services.slice(0,-1),running]});await tick();test.stopRuntimePolling();
    assert.equal(test.state.services.at(-1).ready,true);assert.equal(get('stop-runtime-vega').disabled,false);
    assert.equal(get('start-runtime-vega').disabled,true);
  }

  // Long assignment transcripts are preserved; the UI uses Unicode character
  // counts to match the server rather than UTF-16 code units or HTML maxlength.
  {
    const {test,get,pending,requests}=setup();test.bindEvents();
    const field=get('assignment-details');
    const enter=value=>{field.value=value;field.listeners.get('input')({target:field});};
    const transcript='00:00:01.000 --> 00:00:06.000\nSynthetic reference 😀\n'.repeat(600)+'TRANSCRIPT_END';
    enter(transcript);get('submission-text').value='Synthetic response.';
    assert.equal(get('assignment-char-count').textContent,`${Array.from(transcript).length.toLocaleString()} / 200,000 characters`);
    assert.ok(Array.from(transcript).length>20000);
    const grading=test.grade();
    assert.equal(JSON.parse(pending().options.body).assignment_details,transcript,'Grade sends the entire transcript unchanged');
    respond(pending(),{results:[{ok:false,label:'A',error:'Synthetic unavailable'},{ok:false,label:'B',error:'Synthetic unavailable'}],comparison:[]});
    await grading;
    test.clearSubmission();
    assert.equal(field.value,transcript);assert.equal(test.state.assignmentDetails,transcript,'Next student retains the assignment');
    get('submission-text').value='Synthetic response.';
    enter('😀'.repeat(200000));
    assert.equal(get('assignment-char-count').textContent,'200,000 / 200,000 characters');
    assert.equal(field.getAttribute('aria-invalid'),'false');
    assert.doesNotThrow(()=>test.validate(),'Astral characters count once, matching Python');
    enter(field.value+'x');
    assert.equal(get('assignment-char-count').textContent,'200,001 / 200,000 characters · over the limit');
    assert.equal(field.getAttribute('aria-invalid'),'true');
    let focused=false;field.focus=()=>{focused=true;};
    const before=requests.length;await test.grade();
    assert.equal(requests.length,before,'Oversized assignment is blocked before any request');
    assert.equal(Array.from(field.value).length,200001,'Pasting never silently cuts the text');
    assert.equal(focused,true);assert.match(get('global-status').textContent,/assignment details.*200,000 characters/i);
    const html=fs.readFileSync(require('node:path').join(__dirname,'../grader/static/index.html'),'utf8');
    const textarea=html.match(/<textarea id="assignment-details"[^>]*>/)[0];
    assert.doesNotMatch(textarea,/maxlength/i,'HTML must not cut pasted transcripts');
    assert.match(textarea,/aria-describedby="assignment-char-count assignment-help"/);
  }

  // Preparing a draft never changes the active assignment or previous scores.
  // Only an explicit reviewed-reference action changes the next grading input.
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();
    const source='Synthetic transcript with requirements.\n'.repeat(700)+'END';
    get('assignment-details').value=source;get('assignment-details').listeners.get('input')({target:get('assignment-details')});
    test.state.explanationSettings.provider='apple_fm';
    test.state.result=result;test.state.overrides={c:{points:7,note:'keep'}};
    const before=JSON.stringify([test.state.result,test.state.overrides]);
    const preparing=get('prepare-assignment-reference').click();
    assert.equal(pending().url,'/api/assignment/prepare');
    assert.deepEqual(JSON.parse(pending().options.body),{assignment_details:source,model:'qwen38-27b:q4_k_m'});
    assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before);
    get('submission-text').value='Synthetic response.';await test.grade();assert.equal(requests.length,1,'Preparing excludes a new grading request');
    const reference='Summarize the mechanism and its impact. Preserve the explicit requirements.';
    respond(pending(),{reference,model:'qwen38-27b:q4_k_m',source_characters:Array.from(source).length,chunks:4});await preparing;
    assert.equal(get('assignment-details').value,source);assert.equal(test.state.assignmentDetails,source);
    assert.equal(get('assignment-reference-draft').value,reference);assert.equal(test.state.assignmentReference.applied,null);
    assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before,'Generated draft leaves scores untouched');
    const edited=reference+' Include a relevant example.';
    get('assignment-reference-draft').value=edited;get('assignment-reference-draft').listeners.get('input')({target:get('assignment-reference-draft')});
    assert.equal(JSON.stringify([test.state.result,test.state.overrides]),before,'Unapplied draft editing leaves scores untouched');
    get('apply-assignment-reference').click();
    assert.equal(test.state.assignmentReference.applied,edited);assert.equal(test.state.result,null);
    assert.match(get('assignment-reference-active').textContent,/Grading uses your reviewed reference/);
    const grading=test.grade();assert.equal(JSON.parse(pending().options.body).assignment_details,edited);
    respond(pending(),{results:[{ok:false,label:'A',error:'Synthetic unavailable'},{ok:false,label:'B',error:'Synthetic unavailable'}],comparison:[]});await grading;
    test.clearSubmission();assert.equal(test.state.assignmentReference.applied,edited);assert.equal(test.state.assignmentDetails,source);
    assert.equal(JSON.stringify(test.workspaceSnapshot()).includes(source),false,'Source stays out of saved settings');
    assert.equal(JSON.stringify(test.workspaceSnapshot()).includes(edited),false,'Draft stays out of saved settings');
    get('restore-assignment-source').click();assert.equal(test.state.assignmentReference.applied,null);assert.equal(get('assignment-reference-draft').value,edited);
    get('submission-text').value='Another synthetic response.';
    const restored=test.grade();assert.equal(JSON.parse(pending().options.body).assignment_details,source);
    respond(pending(),{results:[{ok:false,label:'A',error:'Synthetic unavailable'},{ok:false,label:'B',error:'Synthetic unavailable'}],comparison:[]});await restored;
    get('apply-assignment-reference').click();test.state.result=result;
    get('assignment-reference-draft').value='Revised reference.';get('assignment-reference-draft').listeners.get('input')({target:get('assignment-reference-draft')});
    assert.equal(test.state.assignmentReference.applied,null);assert.equal(test.state.result,null,'Editing an applied reference invalidates its scores');
  }

  for (const change of ['cancel','source','model','draft','pagehide']) {
    const {test,get,pending,result,windowEvents}=setup();test.bindEvents();
    const source='Full synthetic source.';
    get('assignment-details').value=source;get('assignment-details').listeners.get('input')({target:get('assignment-details')});
    const preparing=get('prepare-assignment-reference').click(), request=pending();
    test.state.result=result;
    if(change==='cancel')get('cancel-assignment-reference').click();
    if(change==='source'){get('assignment-details').value='New source';get('assignment-details').listeners.get('input')({target:get('assignment-details')});}
    if(change==='model'){get('explanation-model').value='other-local';get('explanation-model').listeners.get('input')();}
    if(change==='draft'){get('assignment-reference-draft').value='Manually written draft';get('assignment-reference-draft').listeners.get('input')({target:get('assignment-reference-draft')});}
    if(change==='pagehide')windowEvents.get('pagehide')();
    assert.equal(request.options.signal.aborted,true,change+' aborts preparation');
    respond(request,{reference:'STALE_DRAFT',model:'qwen38-27b:q4_k_m',source_characters:source.length,chunks:1});await preparing;
    assert.notEqual(get('assignment-reference-draft').value,'STALE_DRAFT',change+' prevents late draft replacement');
    assert.equal(test.state.assignmentReference.busy,false);
    if(change==='cancel'||change==='draft')assert.equal(test.state.result,result,'Canceling or editing an unapplied draft keeps results');
    if(change==='pagehide'){assert.equal(test.state.assignmentDetails,'');assert.equal(get('assignment-details').value,'');assert.equal(test.state.assignmentReference.draft,'');assert.equal(test.state.assignmentReference.applied,null);}
  }

  for (const malformed of [{reference:''},{reference:'x'.repeat(4001)},{source_characters:999},{chunks:0}]) {
    const {test,get,pending,result}=setup();test.bindEvents();
    const source='Synthetic source';test.state.assignmentDetails=source;get('assignment-details').value=source;
    test.state.result=result;
    const preparing=get('prepare-assignment-reference').click();
    respond(pending(),{reference:'Possible draft',model:'qwen38-27b:q4_k_m',source_characters:source.length,chunks:1,...malformed});await preparing;
    assert.match(get('assignment-reference-status').textContent,/invalid reference draft/);
    assert.equal(test.state.result,result);assert.equal(test.state.assignmentReference.applied,null);assert.equal(get('assignment-details').value,source);
  }

  {
    const {test,get}=setup();test.bindEvents();
    get('assignment-reference-draft').value='😀'.repeat(4000);get('assignment-reference-draft').listeners.get('input')({target:get('assignment-reference-draft')});
    assert.equal(get('assignment-reference-count').textContent,'4,000 / 4,000 characters');get('apply-assignment-reference').click();
    assert.equal(Array.from(test.state.assignmentReference.applied).length,4000);
    get('assignment-reference-draft').value+='x';get('assignment-reference-draft').listeners.get('input')({target:get('assignment-reference-draft')});
    get('apply-assignment-reference').click();assert.equal(test.state.assignmentReference.applied,null);assert.equal(get('assignment-reference-draft').getAttribute('aria-invalid'),'true');
    assert.equal(get('assignment-reference-draft').value.length,8001,'Oversized drafts are retained for editing');
  }

  {
    const {test,get,result,pending}=setup();test.bindEvents();
    get('submission-text').value='Synthetic test text';
    get('grading-guidance').value='Reward clear understanding; reduce only for major issues.';
    get('grading-guidance').listeners.get('input')({target:get('grading-guidance')});
    const grading=test.grade();
    assert.equal(JSON.parse(pending().options.body).grading_guidance,test.state.gradingGuidance);
    const revision=test.state.revision;
    get('grading-guidance').value='Updated instructor guidance';
    get('grading-guidance').listeners.get('input')({target:get('grading-guidance')});
    assert.equal(test.state.revision,revision+1);
    pending().resolve({ok:true,json:async()=>({results:[{ok:true,label:'A',result},{ok:true,label:'B',result}],comparison:[]})});
    await grading;
    assert.equal(test.state.result,null);assert.equal(test.state.comparison,null);
    assert.throws(()=>test.exportResult(),/Compare a submission/);
    test.state.result=result;test.state.comparison={results:[{ok:true,label:'A',result},{ok:true,label:'B',result}],comparison:[]};
    get('grading-guidance').value='';get('grading-guidance').listeners.get('input')({target:get('grading-guidance')});
    assert.equal(test.state.gradingGuidance,'');assert.equal(test.state.result,null);
    const baseline=test.grade();
    assert.equal(JSON.parse(pending().options.body).grading_guidance,'','An empty policy is sent explicitly for unchanged baseline behavior');
    pending().resolve({ok:true,json:async()=>({results:[{ok:false,label:'A',error:'Synthetic failure'},{ok:false,label:'B',error:'Synthetic failure'}],comparison:[]})});
    await baseline;
    test.state.gradingGuidance='x'.repeat(12001);
    assert.throws(()=>test.validate(),/12,000 characters/);
  }
  {
    const {test,get,windowEvents,result,pending}=setup();
    test.bindEvents();get('submission-text').value='Synthetic student text';get('submission-name').value='Synthetic student';
    const grading=test.grade();
    assert.equal(pending().url,'/api/compare');assert.equal(test.activeRequests.size,1);
    assert.equal(pending().options.headers['X-Margin-Scoring-Version'],'4');
    assert.ok(JSON.parse(pending().options.body).models.every(model => model.scoring_mode === 'suggest'),'Provisional suggestions are the default for both models');
    const previous=test.state.revision;
    windowEvents.get('pagehide')();
    assert.equal(test.state.revision,previous+1);assert.equal(pending().options.signal.aborted,true);
    pending().resolve({ok:true,json:async()=>({results:[{ok:true,label:'A',result},{ok:false,label:'B',error:'offline'}],comparison:[]})});
    await grading;
    assert.equal(test.state.result,null);assert.equal(test.state.comparison,null);assert.equal(get('submission-text').value,'');assert.equal(get('submission-name').value,'');assert.equal(get('grading-status').textContent,'');assert.equal(test.activeRequests.size,0);
  }
  {
    const {test,get,windowEvents,pending}=setup();test.bindEvents();
    const extraction=test.extractFile({name:'synthetic.txt',size:20},'submission');
    windowEvents.get('pagehide')();
    pending().resolve({ok:true,json:async()=>({text:'Must not return',filename:'synthetic.txt',warnings:[]})});
    await extraction;assert.equal(get('submission-text').value,'');assert.equal(get('submission-name').value,'');assert.equal(get('global-status').textContent,'');
  }
  {
    const {test,get}=setup();get('submission-text').value='Synthetic text';
    test.state.rubric.criteria[0].levels.pop();assert.throws(()=>test.validate(),/between 2 and 12/);
    assert.throws(()=>test.normalizeRubric(test.state.rubric),/between 2 and 12/);
    test.state.rubric.criteria[0].description='';assert.throws(()=>test.validate(),/Describe what/);
  }
  for (const scenario of [
    { name:'Summary', maximum:9, topLabel:'Missing', topProbability:0.3523, levels:[['above','Above competent',9,0.2601],['competent','Competent',6,0.2559],['needs','Needs improvement',3,0.1317],['missing','Missing',0,0.3523]] },
    { name:'Grammar', maximum:2, topLabel:'Unclear response', topProbability:0.5389, levels:[['above','Above competent',2,0.4611],['missing','Unclear response',0,0.5389]] },
    { name:'Grammar positive preference', maximum:2, topLabel:'Above competent', topProbability:0.5389, levels:[['above','Above competent',2,0.5389],['missing','Unclear response',0,0.4611]] }
  ]) for (const scoringMode of ['suggest','strict_review']) {
    const {test,get,pending}=setup();
    const withheld = scoringMode === 'strict_review';
    const topLevel = scenario.levels.find((level) => level[1] === scenario.topLabel);
    const zeroLevel = scenario.levels.find((level) => level[2] === 0);
    test.state.models.forEach(entry=>entry.settings.scoring_mode=scoringMode);
    test.state.rubric.criteria[0].name = scenario.name;
    test.state.rubric.criteria[0].levels = scenario.levels.map(([id,label,points]) => ({id,label,points,description:''}));
    const probabilities = scenario.levels.map(([id,label,points,probability]) => ({id,label,points,probability}));
    const uncertain = {id:'c',name:scenario.name,points:withheld ? null : topLevel[2],max_points:scenario.maximum,level_id:withheld ? null : topLevel[0],level_label:withheld ? null : scenario.topLabel,description:'',confidence:scenario.topProbability,needs_review:true,status:withheld ? 'review_required' : 'provisional',review_reason:withheld ? 'Top probability is below the review threshold. No score was assigned.' : 'Top probability is below the review threshold; review this provisional score.',top_choice:{id:topLevel[0],label:scenario.topLabel,points:topLevel[2],description:'',probability:scenario.topProbability},probabilities};
    const confidentZero = {...uncertain,points:0,level_id:zeroLevel[0],level_label:zeroLevel[1],confidence:0.9,needs_review:false,status:'suggested',review_reason:null,top_choice:{id:zeroLevel[0],label:zeroLevel[1],points:0,description:'',probability:0.9}};
    const a = {total:withheld ? null : topLevel[2],percentage:withheld ? null : topLevel[2] / scenario.maximum * 100,max_points:scenario.maximum,suggested_subtotal:withheld ? 0 : topLevel[2],scored_criteria:withheld ? 0 : 1,review_required_criteria:1,status:withheld ? 'review_required' : 'provisional',criteria:[uncertain],rubric:test.state.rubric,submission_name:'Synthetic student',assignment_details:'Synthetic assignment'};
    const b = {...a,total:0,percentage:0,scored_criteria:1,review_required_criteria:0,status:'suggested',criteria:[confidentZero]};
    get('submission-text').value='Synthetic assessment fixture';
    const grading=test.grade();
    assert.equal(pending().options.headers['X-Margin-Scoring-Version'],'4');
    assert.ok(JSON.parse(pending().options.body).models.every(model => model.scoring_mode === scoringMode));
    pending().resolve({ok:true,json:async()=>({results:[{label:'A',ok:true,result:a},{label:'B',ok:true,result:b}],comparison:[{id:'c',name:scenario.name,model_a_points:withheld ? null : topLevel[2],model_b_points:0,disagrees:withheld ? null : topLevel[2] !== 0}]})});
    await grading;
    const content=get('results-content');
    assert.match(content.textContent,/Instructor grading guidance used/);
    const blocks=content.querySelectorAll('.model-decision-block');
    assert.equal(blocks.length,2);
    assert.match(blocks[0].textContent,withheld ? /Review required/ : /Provisional suggestion · review recommended/);
    assert.match(blocks[0].textContent,new RegExp(`Top preference: ${scenario.topLabel}`));
    assert.equal(blocks[0].querySelectorAll('.criterion-score').length,withheld ? 0 : 1);
    if (!withheld) {
      assert.equal(blocks[0].querySelectorAll('.criterion-score')[0].textContent,`${topLevel[2]}/ ${scenario.maximum}`);
      assert.match(content.textContent,/Provisional model suggestion/);
    }
    assert.equal(blocks[1].querySelectorAll('.criterion-score')[0].textContent,`0/ ${scenario.maximum}`,'A confident zero remains a real zero');
    assert.equal(content.querySelectorAll('.comparison-score')[0].textContent,`${withheld ? '—' : topLevel[2]} / ${scenario.maximum}`);
    assert.equal(get('final-total').textContent,'—');
    if (withheld) {
      assert.match(content.textContent,/No criterion has a suggested score from at least two models/);
      assert.equal(content.querySelectorAll('.agreement-badge').length,0);
    }
    const input=content.querySelectorAll('input')[0];
    assert.equal(input.value,'');assert.equal(input.placeholder,'Enter score');
    const exported=test.exportResult();
    assert.equal(exported.results[0].result.criteria[0].points,withheld ? null : topLevel[2]);
    assert.equal(exported.results[0].result.total,withheld ? null : topLevel[2]);
    assert.equal(exported.results[0].result.criteria[0].top_choice.points,topLevel[2]);
    assert.equal(exported.results[0].result.criteria[0].top_choice.probability,scenario.topProbability);
    assert.equal(exported.results[0].result.criteria[0].probabilities.length,scenario.levels.length);
    assert.equal(exported.review.total,null);
    const rows=test.resultCsvRows(exported), headers=rows[0], row=rows[1], total=rows[2];
    assert.ok(rows.every(item=>item.length===headers.length));
    assert.equal(row[headers.indexOf('Model A score')],withheld ? '' : topLevel[2]);
    assert.equal(row[headers.indexOf('Model A status')],withheld ? 'review_required' : 'provisional');
    assert.equal(row[headers.indexOf('Model A top preference')],scenario.topLabel);
    assert.equal(row[headers.indexOf('Model A top preference rubric points')],topLevel[2]);
    assert.equal(row[headers.indexOf('Model A top preference probability')],scenario.topProbability);
    assert.equal(JSON.parse(row[headers.indexOf('Model A probabilities JSON')]).length,scenario.levels.length);
    assert.equal(total[headers.indexOf('Model A score')],withheld ? '' : topLevel[2]);
    assert.equal(row[headers.indexOf('Model B score')],0);
    assert.equal(row[headers.indexOf('Instructor score')],'');
    input.value='0';input.listeners.get('input')();
    assert.equal(get('final-total').textContent,'0');
    const confirmed=test.exportResult();assert.equal(confirmed.review.total,0);assert.equal(confirmed.review.status,'instructor_confirmed');
    assert.equal(confirmed.results[0].result.criteria[0].points,withheld ? null : topLevel[2],'Instructor review never rewrites a model score');
  }
  // Dynamic entries determine enabled count, order, per-model preferences, and every export column.
  {
    const {test,get,result,requests,pending}=setup();test.renderSettings();test.bindEvents();
    get('submission-text').value='Synthetic dynamic workspace';
    get('enabled-m2').checked=false;get('enabled-m2').listeners.get('change')();
    const single=test.grade();assert.equal(JSON.parse(pending().options.body).models.length,1);
    respond(pending(),{results:[{label:'Only Laya',ok:true,result}],comparison:[{id:'c',model_a_points:9,model_b_points:null,disagrees:null}]});await single;
    assert.equal(get('results-content').querySelectorAll('.comparison-total').length,1);
    assert.equal(test.exportResult().results.length,1);assert.equal(test.state.explanations.length,0);
    const oldResult=test.state.result;
    for(let i=3;i<=5;i++) test.addModel({id:`custom-${i}`,name:`Local ${i}`,settings:test.modelSettings({provider:'systemone',model:`local-${i}`,endpoint:`http://127.0.0.1:${1200+i}/v1/systemone`})});
    assert.ok(oldResult);assert.equal(test.state.result,null,'Adding a model invalidates previous scores');
    get('enabled-m2').checked=true;get('enabled-m2').listeners.get('change')();
    const fifthId=test.state.models[4].id;
    for(let i=0;i<4;i++) test.moveModel(fifthId,-1);
    assert.equal(test.state.models[0].id,fifthId);
    get(`display_name-${fifthId}`).value='<b>My local model</b>';get(`display_name-${fifthId}`).listeners.get('input')();
    get(`confidence_threshold-${fifthId}`).value='80';get(`confidence_threshold-${fifthId}`).listeners.get('input')();
    get(`max_input_chars-${fifthId}`).value='100';get(`max_input_chars-${fifthId}`).listeners.get('input')();
    get(`scoring_mode-${fifthId}`).value='strict_review';get(`scoring_mode-${fifthId}`).listeners.get('change')();
    const configured=test.workspaceSnapshot();assert.equal(configured.models.length,5);
    const multiple=test.grade(),payload=JSON.parse(pending().options.body);
    assert.deepEqual(payload.models.map(model=>model.model),['local-5','local-test','clef-test','local-3','local-4']);
    assert.equal(payload.models[0].display_name,'<b>My local model</b>');assert.equal(payload.models[0].confidence_threshold,0.8);assert.equal(payload.models[0].max_input_chars,100);assert.equal(payload.models[0].scoring_mode,'strict_review');
    assert.equal(payload.models[1].confidence_threshold,0.65);assert.equal(payload.models[1].scoring_mode,'suggest','Threshold/mode changes are per model');
    const entries=payload.models.map((settings,index)=>index===2?{label:settings.model,ok:false,error:'Synthetic offline'}:{label:settings.display_name||settings.model,ok:true,result:{...result,model:settings.model,total:index===4?null:9,criteria:[{...result.criteria[0],points:index===4?null:9,level_id:index===4?null:'yes',needs_review:index===4,level_label:index===4?null:'Demonstrated'}]}});
    respond(pending(),{results:entries,comparison:[{id:'c',disagrees:false,available_models:3}]});await multiple;
    assert.equal(get('results-content').querySelectorAll('.comparison-total').length,5);
    assert.equal(get('results-content').querySelectorAll('.model-decision-block').length,5);
    assert.match(get('results-content').textContent,/3 available models agree/);
    assert.equal(get('results-content').querySelectorAll('b').length,0,'Display names are text, never HTML');
    const exported=test.exportResult(),csv=test.resultCsvRows(exported);assert.equal(exported.results.length,5);assert.equal(csv[1][csv[0].indexOf('Model E score')],'');
    assert.equal(csv[1][csv[0].indexOf('Model C status')],'unavailable');assert.ok(csv.every(row=>row.length===csv[0].length));
    test.removeModel('m1');assert.equal(test.state.result,null);assert.equal(test.state.models.length,4);
    while(test.state.models.length>2)test.removeModel(test.state.models.at(-1).id);
    const two=test.grade();assert.equal(JSON.parse(pending().options.body).models.length,2);respond(pending(),{results:entries.slice(0,2),comparison:[]});await two;
    assert.equal(test.exportResult().results.length,2,'Historical two-model exports remain supported');
    while(test.state.models.length)test.removeModel(test.state.models[0].id);
    assert.equal(test.workspaceSnapshot().models.length,0,'An empty configuration can be saved');
    const count=requests.length;await test.grade();assert.equal(requests.length,count);assert.match(get('global-status').textContent,/Enable at least one/);
    for(let i=0;i<9;i++) test.addModel({id:`custom-${i}`,settings:test.modelSettings({provider:'laya',model:`path-${i}`})});
    assert.equal(test.state.models.length,8);assert.match(get('workspace-status').textContent,/Eight models/);
  }
  // Save/load/import only contain whitelisted settings, preserve student context, and reject late changes.
  {
    const {test,get,result,requests,pending}=setup();test.renderSettings();test.bindEvents();
    test.state.assignmentDetails='PRIVATE assignment';test.state.gradingGuidance='PRIVATE guidance';get('submission-text').value='PRIVATE student';get('submission-name').value='PRIVATE name';
    test.state.rubric.title='PRIVATE rubric';test.state.models[0].student_text='PRIVATE extra';test.state.models[0].settings.secret='PRIVATE extra setting';
    test.state.result=result;test.state.comparison={results:[{ok:true,label:'A',result}],comparison:[]};test.state.overrides={c:{points:7,note:'PRIVATE review'}};
    const save=test.workspaceAction('save'),body=JSON.parse(pending().options.body);
    assert.equal(pending().url,'/api/workspace');assert.equal(pending().options.method,'PUT');
    assert.deepEqual(Object.keys(body).sort(),['explanation_settings','models','schema_version','vision_settings']);assert.doesNotMatch(JSON.stringify(body),/PRIVATE/);
    respond(pending(),{workspace:body,saved:true});await save;
    assert.equal(test.state.result,result,'Saving configuration does not change grading state');assert.equal(test.state.overrides.c.points,7);
    const replacement={...body,models:[body.models[1]],explanation_settings:{enabled:true,model:'another-installed:4b'}};
    const load=test.workspaceAction('load');respond(pending(),{workspace:replacement,saved:true});await load;
    assert.equal(test.state.models.length,1);assert.equal(test.state.models[0].id,'m2');assert.equal(test.state.explanationSettings.model,'another-installed:4b');
    assert.equal(get('submission-text').value,'PRIVATE student');assert.equal(get('submission-name').value,'PRIVATE name');assert.equal(test.state.rubric.title,'PRIVATE rubric');assert.equal(test.state.assignmentDetails,'PRIVATE assignment');assert.equal(test.state.gradingGuidance,'PRIVATE guidance');assert.equal(test.state.result,null,'Changing configuration invalidates old scores');
    const staleLoad=test.workspaceAction('load');get('display_name-m2').value='Newer name';get('display_name-m2').listeners.get('input')();respond(pending(),{workspace:body,saved:true});await staleLoad;
    assert.equal(test.state.models.length,1);assert.equal(test.state.models[0].settings.display_name,'Newer name');assert.match(get('workspace-status').textContent,/discarded/);
    const count=requests.length;
    await test.workspaceAction('import',{size:100,text:async()=>JSON.stringify({...body,text:'PRIVATE student'})});assert.equal(requests.length,count,'Unknown student fields are rejected before sending');
    assert.match(get('workspace-status').textContent,/Rubrics, submissions, and scores/);
    const raw=JSON.stringify(replacement,null,2),importing=test.workspaceAction('import',{size:raw.length,text:async()=>raw});await tick();
    assert.equal(pending().url,'/api/workspace/validate');assert.equal(pending().options.body,raw,'Raw JSON retains duplicate keys for server rejection');respond(pending(),{workspace:replacement});await importing;
    assert.equal(requests.filter(request=>request.options.method==='PUT').length,1,'Import and edits never save automatically');
    assert.throws(()=>test.normalizeWorkspace({...replacement,models:[replacement.models[0],replacement.models[0]]}),/unique ID/);
    const endpoint=JSON.parse(JSON.stringify(replacement));endpoint.models[0].settings.endpoint='https://remote.example/v1/systemone';assert.throws(()=>test.normalizeWorkspace(endpoint),/loopback/);
    assert.doesNotMatch(original,/localStorage|sessionStorage|indexedDB/);
  }
  // Existing settings files have no display-contract field. Loading them in
  // the updated page preserves the settings while every new grade sends v4.
  {
    const {test,get,pending}=setup();test.bindEvents();
    const saved={schema_version:1,models:[{id:'saved-vega',enabled:true,preset_id:'vega',settings:{provider:'systemone',display_name:'Saved local reviewer',endpoint:'http://127.0.0.1:1239/v1/systemone',model:'laya-vega',confidence_threshold:0.72,scoring_mode:'strict_review',max_input_chars:50000}}],explanation_settings:{enabled:false,model:'qwen38-27b:q4_k_m'}};
    const loading=test.workspaceAction('load');respond(pending(),{workspace:saved,saved:true});await loading;
    assert.deepEqual(JSON.parse(JSON.stringify(test.currentModels())),[saved.models[0].settings]);
    get('submission-text').value='Synthetic evidence for a saved workspace.';
    const grading=test.grade();
    assert.equal(pending().options.headers['X-Margin-Scoring-Version'],'4');
    assert.deepEqual(JSON.parse(pending().options.body).models,[saved.models[0].settings]);
    respond(pending(),{results:[{label:'Saved reviewer',ok:false,error:'Synthetic unavailable'}],comparison:[]});await grading;
    assert.equal(Object.hasOwn(test.workspaceSnapshot().models[0].settings,'scoring_version'),false,'Display contract is not a persisted model preference');
  }

  // Local catalog search and bundled-runtime controls never invoke arbitrary endpoints or commands.
  {
    const {test,get,pending,requests,windowEvents}=setup();
    test.state.catalog=[{id:'laya',name:'Laya',description:'Embedded',settings:test.currentModels()[0],service_id:null},{id:'clef',name:'Clef',description:'Decision server',settings:test.currentModels()[1],service_id:'clef'}];
    test.state.models[1].settings.display_name='My custom reviewer';test.renderSettings();test.bindEvents();
    get('model-search').value='custom reviewer';get('model-search').listeners.get('input')();assert.match(get('model-search-results').textContent,/My custom reviewer/);assert.doesNotMatch(get('model-search-results').textContent,/Embedded/);assert.equal(requests.length,0);
    test.state.services=[{id:'clef',name:'Clef',status:'external',owned:false,can_start:false,can_stop:true,message:'Already running'},{id:'d3',name:'D3',status:'stopped',owned:false,can_start:true,can_stop:false}];test.renderSettings();
    assert.equal(get('stop-runtime-clef').disabled,true);await test.runtimeAction('clef','stop');await test.runtimeAction('anything','start');assert.equal(requests.length,0);
    const starting=test.runtimeAction('d3','start');assert.equal(pending().url,'/api/runtimes/d3/start');assert.equal(pending().options.body,undefined);
    await test.runtimeAction('d3','start');assert.equal(requests.length,1,'Duplicate launch clicks are ignored');
    respond(pending(),{service:{id:'d3',name:'D3',status:'starting',owned:true,can_start:false,can_stop:true}});await starting;
    assert.equal(pending().url,'/api/runtimes');respond(pending(),{services:[{id:'d3',name:'D3',status:'running',owned:true,ready:true,can_start:false,can_stop:true}]});await tick();
    assert.equal(get('stop-runtime-d3').disabled,false);assert.match(get('runtime-list').textContent,/running · ready/);
    const checking=test.refreshRuntimes();windowEvents.get('pagehide')();assert.equal(pending().options.signal.aborted,true);respond(pending(),{services:[{id:'clef',name:'Late service',status:'running'}]});await checking;
    assert.equal(test.state.services[0].id,'d3','Stale runtime responses never update a restored page');test.stopRuntimePolling();
  }
  // Explanations require the entire selected set, from two through eight; one model never triggers one.
  for(const count of [1,2,5]) {
    const {test,get,result,pending,requests}=setup();
    test.state.models=Array.from({length:count},(_,index)=>configEntry(test,index+1,{provider:'systemone',endpoint:`http://127.0.0.1:${1300+index}/v1/systemone`,model:`dynamic-${index}`}));
    test.state.explanationSettings={enabled:true,model:'qwen38-27b:q4_k_m'};
    test.state.rubric.criteria[0].levels.splice(1,0,{id:'partial',label:'Partial',points:6,description:''});get('submission-text').value='Synthetic dynamic explanation';
    const grading=test.grade(),sent=JSON.parse(pending().options.body);
    const entries=sent.models.map(settings=>({label:settings.model,ok:true,result:{...result,model:settings.model,provider:settings.provider,total:6,criteria:[{...result.criteria[0],level_id:'partial',level_label:'Partial',points:6,confidence:0.9}]}}));
    respond(pending(),{results:entries,comparison:[{id:'c',disagrees:count===1?null:false,comparison_receipt:count===1?null:'dynamic-receipt'}]});await grading;
    assert.equal(requests.length,count===1?1:2);
    if(count===1){assert.equal(test.state.explanations.length,0);continue;}
    const body=JSON.parse(pending().options.body);assert.equal(body.decisions.length,count);assert.deepEqual(body.decisions.map(row=>row.model),sent.models.map(model=>model.model));assert.deepEqual(body.decisions.map(row=>row.endpoint),sent.models.map(model=>model.endpoint));
    const instructor=get('results-content').querySelectorAll('input')[0];instructor.value='8';instructor.listeners.get('input')();
    respond(pending(),{status:'ok',mode:'agreement',verdict:'agree',criterion_id:'c',explanation:'Synthetic local review.',evidence:[],model:'qwen38-27b:q4_k_m'});await tick();
    assert.equal(test.state.overrides.c.points,8);assert.ok(test.exportResult().results.every(entry=>entry.result.criteria[0].points===6));
  }
  // Four requested models keep stable identities through success, failures, review, and exports.
  {
    const {test,get,result,pending,requests}=setup();
    test.state.models[2]=configEntry(test,3,{provider:'systemone',endpoint:'http://127.0.0.1:1236/v1/systemone',model:'startlux-test'});
    test.state.models[3]=configEntry(test,4,{provider:'systemone',endpoint:'http://127.0.0.1:1238/v1/systemone',model:'d3-test'});
    test.state.models.forEach(entry=>entry.settings.scoring_mode='strict_review');
    test.renderSettings();
    test.bindEvents(); get('submission-text').value='Synthetic four-model comparison';
    const grading=test.grade(), payload=JSON.parse(pending().options.body);
    assert.deepEqual(payload.models.map(model=>model.model),['local-test','clef-test','startlux-test','d3-test']);
    assert.ok(payload.models.every(model=>model.scoring_mode==='strict_review' && model.confidence_threshold===0.65 && model.max_input_chars===24000));
    const scored={...result,model:'local-test',criteria:[{...result.criteria[0],level_id:'yes',level_label:'Demonstrated',confidence:0.8,needs_review:false,probabilities:[]}]};
    const withheld={...scored,model:'d3-test',total:null,status:'review_required',criteria:[{...scored.criteria[0],points:null,level_id:null,level_label:null,needs_review:true,top_choice:{label:'Demonstrated',points:9,probability:0.55}}]};
    const entries=[{label:'Model A · Laya',ok:true,result:scored},{label:'Model B · Clef',ok:false,error:'Synthetic offline server'},{label:'Model C · StartLux',ok:true,result:{...scored,model:'startlux-test'}},{label:'Model D · D3',ok:true,result:withheld}];
    pending().resolve({ok:true,json:async()=>({results:entries,comparison:[{id:'c',available_models:2,model_points:[9,null,9,null],model_level_ids:['yes',null,'yes',null],disagrees:false}],warnings:[]})});
    await grading;
    const content=get('results-content'), blocks=content.querySelectorAll('.model-decision-block');
    assert.equal(content.querySelectorAll('.comparison-total').length,4); assert.equal(blocks.length,4);
    assert.match(blocks[1].textContent,/Synthetic offline server/); assert.equal(blocks[1].querySelectorAll('.criterion-score').length,0);
    assert.match(blocks[3].textContent,/Review required/); assert.equal(blocks[3].querySelectorAll('.criterion-score').length,0);
    assert.match(content.textContent,/2 available models agree/); assert.doesNotMatch(content.textContent,/All 4 models agree/);
    assert.match(get('grading-status').textContent,/3 \/ 4 models returned/);
    assert.equal(content.querySelectorAll('input')[0].value,''); assert.equal(get('final-total').textContent,'—');
    const exported=test.exportResult(), rows=test.resultCsvRows(exported), headers=rows[0], row=rows[1];
    assert.equal(exported.results.length,4); assert.ok(rows.every(item=>item.length===headers.length));
    for (const [index,letter] of ['A','B','C','D'].entries()) assert.equal(row[headers.indexOf(`Model ${letter}`)],entries[index].label);
    assert.equal(row[headers.indexOf('Model C score')],9); assert.equal(row[headers.indexOf('Model B score')],''); assert.equal(row[headers.indexOf('Model D score')],'');
    assert.equal(row[headers.indexOf('Model B status')],'unavailable'); assert.equal(row[headers.indexOf('Model D status')],'review_required');
    assert.equal(row[headers.indexOf('Model D top preference probability')],0.55);
    assert.equal(rows[2][headers.indexOf('Model D score')],''); assert.equal(exported.review.total,null);
    get('model-m3').value='updated-startlux';get('model-m3').listeners.get('input')();
    assert.equal(test.state.result,null);assert.throws(()=>test.exportResult(),/Compare a submission/);
    // Probes are sequential because the local backend serializes connection checks.
    const before=requests.length, probing=get('probe-model').listeners.get('click')();
    for (let i=0;i<4;i++) {
      assert.equal(requests.length,before+i+1); assert.equal(test.activeRequests.size,1);
      assert.equal(pending().url,'/api/probe');
      assert.equal(JSON.parse(pending().options.body).settings.model,['local-test','clef-test','updated-startlux','d3-test'][i]);
      pending().resolve({ok:i!==1,json:async()=>i===1?{error:'Synthetic connection failure'}:{ok:true,message:'Ready'}});
      await new Promise(resolve=>setImmediate(resolve));
    }
    await probing;assert.equal(test.activeRequests.size,0);assert.equal(test.state.busy,false);
    assert.match(get('model-status').textContent,/local-test: Ready.*clef-test: Synthetic connection failure.*updated-startlux: Ready.*d3-test: Ready/);
    // Editing the fourth model while a grade is in flight invalidates the whole comparison.
    const stale=test.grade();get('endpoint-m4').value='http://127.0.0.1:1240/v1/systemone';get('endpoint-m4').listeners.get('input')();
    pending().resolve({ok:true,json:async()=>({results:entries,comparison:[]})});await stale;
    assert.equal(test.state.comparison,null);assert.equal(test.state.result,null);
    // No available models produces visible errors and no instructor baseline or export.
    const failed=test.grade();pending().resolve({ok:true,json:async()=>({results:entries.map(entry=>({label:entry.label,ok:false,error:'Synthetic unavailable'})),comparison:[]})});await failed;
    assert.equal(content.querySelectorAll('.comparison-total').length,4);assert.equal(test.state.result,null);
    assert.equal(get('result-actions').hidden,true);assert.match(content.textContent,/No local model returned a grade/);
    const requestCount=requests.length;get('model-m4').value='';get('model-m4').listeners.get('input')();
    await get('probe-model').listeners.get('click')();assert.equal(requests.length,requestCount);
    assert.match(get('model-status').textContent,/Every model needs its local model identifier/);
    await test.grade();assert.equal(requests.length,requestCount);assert.match(get('global-status').textContent,/Every model needs its local model identifier/);

  }
  {
    const {test,get,requests}=setup(); test.state.initialized=false;
    const defaults={rubric:test.state.rubric,comparison_models:test.currentModels(),explanation_settings:test.state.explanationSettings};
    const initializing=test.init();respond(requests.find(r=>r.url==='/api/defaults'),defaults);respond(requests.find(r=>r.url==='/api/model-catalog'),{models:[]});respond(requests.find(r=>r.url==='/api/workspace'),{error:'Malformed saved configuration'},false);await initializing;
    assert.equal(test.state.initialized,true);assert.equal(test.state.models.length,2);
    assert.match(get('workspace-status').textContent,/Saved configuration could not be loaded/);
    assert.equal(requests.length,3,'Failed saved configuration never causes an automatic write');
  }
  // Agreement explanations retain their eligibility, retry, and lifecycle protections.
  for (const variant of ['consensus','custom-model','failure','withheld','full-credit','disabled','stale','next-student','pagehide','disable-after-start','unavailable','retry-success','retry-expired','retry-stale','retry-next','retry-pagehide','missing-proof']) {
    const {test,get,result,pending,requests,windowEvents}=setup();
    test.state.models[2]=configEntry(test,3,{provider:'systemone',model:'startlux-test',endpoint:'http://127.0.0.1:1236/v1/systemone'});test.state.models[3]=configEntry(test,4,{provider:'systemone',model:'d3-test',endpoint:'http://127.0.0.1:1238/v1/systemone'});
    const explanationModel=variant==='custom-model'?'deepseek-r1:70b':'qwen38-27b:q4_k_m';
    test.state.explanationSettings={enabled:variant!=='disabled',model:'qwen38-27b:q4_k_m'};
    test.state.rubric.criteria[0].levels.splice(1,0,{id:'partial',label:'Partial',description:'Some major requirements missing.',points:6});
    const points=variant==='full-credit'?9:6, level=points===9?'yes':'partial';
    const retryCase=variant.startsWith('retry-');
    const queueCase=['stale','next-student','pagehide','disable-after-start'].includes(variant);
    if (queueCase) test.state.rubric.criteria.push({...test.state.rubric.criteria[0],id:'c2',name:'Second synthetic criterion'});
    const scored={...result,total:points,model:'local-test',provider:'laya',criteria:[{...result.criteria[0],points,level_id:level,level_label:'Partial',confidence:0.9,needs_review:false,probabilities:[]}]};
    if (queueCase) scored.criteria.push({...scored.criteria[0],id:'c2',name:'Second synthetic criterion'});
    const entries=['Laya','Clef','StartLux','D3'].map((label,index)=>({label,ok:true,result:{...scored,model:label,provider:index?'systemone':'laya'}}));
    if (variant==='disagreement') entries[3].result={...scored,criteria:[{...scored.criteria[0],points:9,level_id:'yes'}]};
    if (variant==='failure') entries[3]={label:'D3',ok:false,error:'offline'};
    if (variant==='withheld') entries[3].result={...scored,total:null,criteria:[{...scored.criteria[0],points:null,level_id:null}]};
    test.state.assignmentDetails='Synthetic assignment context';test.state.gradingGuidance='Synthetic guidance';
    test.bindEvents();get('submission-text').value='Synthetic evidence only';
    if(variant==='custom-model'){get('explanation-model').value=explanationModel;get('explanation-model').listeners.get('input')();}
    const grading=test.grade();
    pending().resolve({ok:true,json:async()=>({results:entries,comparison:[{id:'c',disagrees:variant==='disagreement',comparison_receipt:variant==='missing-proof'?null:'signed-synthetic-receipt'},{id:'c2',disagrees:false,comparison_receipt:'signed-second-receipt'}],warnings:[]})});
    await grading;
    const eligible=retryCase || ['consensus','custom-model','stale','next-student','pagehide','disable-after-start','unavailable'].includes(variant);
    assert.equal(requests.length,eligible?2:1,`${variant}: no explanation request for ineligible comparison`);
    if (variant==='missing-proof') {assert.equal(test.state.explanations[0].status,'ineligible');assert.match(get('results-content').textContent,/Grade again/);assert.doesNotMatch(get('results-content').textContent,/authorization/);assert.equal(get('results-content').querySelectorAll('.retry-explanation').length,0);continue;}
    if (!eligible) {assert.equal(test.state.explanations.length,0);continue;}
    assert.equal(pending().url,'/api/explain');assert.equal(test.state.busy,false,'Explanations do not block instructor review');
    const payload=JSON.parse(pending().options.body);
    assert.equal(payload.comparison_receipt,'signed-synthetic-receipt');assert.equal(payload.criterion_id,'c');
    assert.equal(payload.text,'Synthetic evidence only');assert.equal(payload.assignment_details,'Synthetic assignment context');assert.equal(payload.grading_guidance,'Synthetic guidance');
    assert.equal(payload.settings.model,explanationModel);assert.equal(payload.decisions.length,4);
    assert.ok(payload.decisions.every(row=>row.ok && row.level_id==='partial' && row.points===6));
    assert.equal(payload.decisions[0].endpoint,null);
    assert.deepEqual(payload.decisions.slice(1).map(row=>row.endpoint),['http://127.0.0.1:1235/v1/systemone','http://127.0.0.1:1236/v1/systemone','http://127.0.0.1:1238/v1/systemone']);
    assert.equal(test.exportResult().explanations[0].status,'pending');
    const content=get('results-content'), instructor=content.querySelectorAll('input')[0];
    instructor.value='9';instructor.listeners.get('input')();
    if (variant==='stale') {get('submission-text').value='Changed submission';get('submission-text').listeners.get('input')();}
    if (variant==='next-student') test.clearSubmission();
    if (variant==='disable-after-start') {get('explanation-enabled').checked=false;get('explanation-enabled').listeners.get('change')();}
    if (variant==='pagehide') {windowEvents.get('pagehide')();assert.equal(pending().options.signal.aborted,true);}
    pending().resolve({ok:variant!=='unavailable',json:async()=>variant==='unavailable'?{error:'Dedicated local Ollama unavailable'}:retryCase?{status:'unavailable',message:'The local explanation model is busy.'}:{status:'ok',criterion_id:'c',verdict:'disagree',explanation:'<script>not executed</script> The rubric deserves another instructor review.',evidence:['Synthetic evidence only'],model:explanationModel}});
    await new Promise(resolve=>setImmediate(resolve));
    if (queueCase) {assert.equal(requests.length,2,'No subsequent queued criterion runs after invalidation');assert.equal(test.state.result,null);assert.equal(test.state.explanations.length,0);assert.equal(content.children.length,0);continue;}
    assert.equal(get('final-total').textContent,'9');assert.equal(test.state.overrides.c.points,9,'Explanation completion preserves entered instructor score');
    const exported=test.exportResult(), explanation=exported.explanations[0];
    assert.ok(exported.results.every(entry=>entry.result.criteria[0].points===6),'Explanation never changes model points');
    assert.equal(exported.review.total,9);
    assert.equal(explanation.status,variant==='unavailable'||retryCase?'unavailable':'ok');
    if (variant==='unavailable') {assert.match(content.textContent,/Dedicated local Ollama unavailable/);assert.equal(content.querySelectorAll('.retry-explanation').length,1);}
    else if (retryCase) {
      const retry=content.querySelectorAll('.retry-explanation')[0]; assert.ok(retry);
      const originalRequest=JSON.parse(pending().options.body);
      retry.listeners.get('click')();retry.listeners.get('click')();
      assert.equal(requests.length,3,'Repeated retry clicks create only one request');
      assert.equal(requests.filter(request=>request.url==='/api/compare').length,1,'Retry never reruns the graders');
      assert.deepEqual(JSON.parse(pending().options.body),originalRequest,'Retry uses the original context, decisions, and receipt');
      assert.equal(content.querySelectorAll('.retry-explanation').length,0);assert.equal(test.exportResult().explanations[0].status,'pending');
      assert.equal(get('final-total').textContent,'9');
      if (variant==='retry-stale') {get('submission-text').value='Edited';get('submission-text').listeners.get('input')();}
      if (variant==='retry-next') test.clearSubmission();
      if (variant==='retry-pagehide') {windowEvents.get('pagehide')();assert.equal(pending().options.signal.aborted,true);}
      pending().resolve({ok:true,json:async()=>variant==='retry-expired'?{status:'ineligible',message:'The original comparison proof expired or no longer matches.'}:{status:'ok',criterion_id:'c',verdict:'agree',explanation:'A synthetic reason.',evidence:[],model:explanationModel}});
      await new Promise(resolve=>setImmediate(resolve));
      assert.equal(requests.length,3);
      if (['retry-stale','retry-next','retry-pagehide'].includes(variant)) {
        assert.equal(test.state.result,null);assert.equal(test.state.explanationContext,null);assert.equal(content.children.length,0);
        retry.listeners.get('click')();assert.equal(requests.length,3,'Detached stale retry buttons cannot send data');
      } else {
        assert.equal(test.state.overrides.c.points,9);assert.equal(get('final-total').textContent,'9');
        assert.ok(test.exportResult().results.every(entry=>entry.result.criteria[0].points===6));
        assert.equal(content.querySelectorAll('.retry-explanation').length,0);
        assert.match(content.textContent,variant==='retry-expired'?/Grade again/:/Agrees with the shared rating/);
        if (variant==='retry-success') assert.equal(test.exportResult().explanations[0].message,undefined,'Completed export has no stale pending message');
      }
    } else {
      assert.match(content.textContent,/Disagrees with the shared rating/);assert.match(content.textContent,/<script>not executed<\/script>/);
      assert.equal(content.querySelectorAll('script').length,0,'Explanation strings are text, never HTML');
      const rows=test.resultCsvRows(exported);assert.equal(rows[1][rows[0].indexOf('Explanation verdict')],'disagree');
      assert.equal(rows[1][rows[0].indexOf('Explanation evidence JSON')],'["Synthetic evidence only"]');
      assert.equal(rows[2][rows[0].indexOf('Explanation verdict')],'');
    }
  }
  // Disagreements use original level identities, including equal points at full credit.
  for (const variant of ['best-fit','zero-fit','uncertain','same-points','retry','stale','next','pagehide']) {
    const {test,get,result,pending,requests,windowEvents}=setup();
    test.state.models[2]=configEntry(test,3,{provider:'systemone',model:'startlux-test',endpoint:'http://127.0.0.1:1236/v1/systemone'});
    test.state.models[3]=configEntry(test,4,{provider:'systemone',model:'d3-test',endpoint:'http://127.0.0.1:1238/v1/systemone'});
    test.state.explanationSettings={enabled:true,model:'deepseek-r1:70b'};
    test.state.rubric.criteria[0].levels.splice(1,0,{id:'partial',label:'Partial',points:6,description:'Some requirements missing.'});
    if (variant==='same-points') test.state.rubric.criteria[0].levels.push({id:'alternative',label:'Other full-credit level',points:9,description:'A different rubric-defined achievement.'});
    const decisions=variant==='same-points'?[['yes',9],['alternative',9],['yes',9],['yes',9]]:[['yes',9],['partial',6],['partial',6],['partial',6]];
    const entries=['Laya','Clef','StartLux','D3'].map((label,index)=>({label,ok:true,result:{...result,model:label,provider:index?'systemone':'laya',total:decisions[index][1],criteria:[{...result.criteria[0],level_id:decisions[index][0],level_label:decisions[index][0],points:decisions[index][1],confidence:0.8,probabilities:[]}]}}));
    const originalResults=JSON.parse(JSON.stringify(entries));
    test.bindEvents();get('submission-text').value='Synthetic disagreement evidence';
    const grading=test.grade();pending().resolve({ok:true,json:async()=>({results:entries,comparison:[{id:'c',disagrees:true,comparison_receipt:'signed-disagreement'}],warnings:[]})});await grading;
    assert.equal(requests.length,2);assert.equal(pending().url,'/api/explain');
    const body=JSON.parse(pending().options.body);assert.equal(body.comparison_receipt,'signed-disagreement');
    assert.deepEqual(body.decisions.map(row=>[row.level_id,row.points]),decisions);
    assert.equal(test.exportResult().explanations[0].mode,'disagreement');
    const content=get('results-content'), instructor=content.querySelectorAll('input')[0];
    assert.match(content.textContent,/reviewing the disagreement/);assert.equal(instructor.value,'');
    instructor.value='7';instructor.listeners.get('input')();
    if (variant==='retry') {
      pending().resolve({ok:true,json:async()=>({status:'unavailable',message:'Busy local model.'})});await new Promise(resolve=>setImmediate(resolve));
      const retry=content.querySelectorAll('.retry-explanation')[0];retry.listeners.get('click')();retry.listeners.get('click')();
      assert.equal(requests.length,3);assert.deepEqual(JSON.parse(pending().options.body),body);
      instructor.value='8';instructor.listeners.get('input')();
    }
    if (variant==='stale') {get('grading-guidance').value='Updated course guidance';get('grading-guidance').listeners.get('input')({target:get('grading-guidance')});}
    if (variant==='next') test.clearSubmission();
    if (variant==='pagehide') {windowEvents.get('pagehide')();assert.equal(pending().options.signal.aborted,true);}
    const bestFit=variant==='uncertain'?null:variant==='zero-fit'?{level_id:'no',label:'Not demonstrated',points:0}:variant==='same-points'?{level_id:'alternative',label:'Other full-credit level',points:9}:{level_id:'partial',label:'Partial',points:6};
    pending().resolve({ok:true,json:async()=>({status:'ok',mode:'disagreement',verdict:bestFit?'best_fit':'uncertain',best_fit_level:bestFit,criterion_id:'c',explanation:'Synthetic explanation of the conflicting ratings.',evidence:['Synthetic disagreement evidence'],model:'deepseek-r1:70b',advisory_only:true})});
    await new Promise(resolve=>setImmediate(resolve));
    if (['stale','next','pagehide'].includes(variant)) {assert.equal(test.state.result,null);assert.equal(test.state.explanationContext,null);assert.equal(content.children.length,0);continue;}
    const expectedInstructor=variant==='retry'?8:7, exported=test.exportResult();
    assert.equal(get('final-total').textContent,String(expectedInstructor));assert.equal(exported.review.total,expectedInstructor);
    assert.equal(content.querySelectorAll('input')[0],instructor,'Advisory completion never recreates instructor fields');
    assert.deepEqual(JSON.parse(JSON.stringify(exported.results)),originalResults,'Original scores, levels, totals, and all model metadata remain unchanged');
    assert.equal(exported.explanations[0].advisory_only,true);assert.equal(exported.explanations[0].mode,'disagreement');
    assert.deepEqual(JSON.parse(JSON.stringify(exported.explanations[0].best_fit_level)),bestFit);
    assert.match(content.textContent,/Explanation only. Model and instructor scores are unchanged/);
    if (bestFit) assert.ok(content.textContent.includes(`Advisory best fit: ${bestFit.label} · ${bestFit.points} rubric points`));
    else {assert.match(content.textContent,/Uncertain · no best-fit rubric level selected/);assert.doesNotMatch(content.textContent,/Advisory best fit:/);}
    const rows=test.resultCsvRows(exported), headers=rows[0], row=rows[1];
    assert.ok(rows.every(item=>item.length===headers.length));
    assert.equal(row[headers.indexOf('Explanation mode')],'disagreement');
    assert.equal(row[headers.indexOf('Advisory best-fit level ID')],bestFit?.level_id||'');
    assert.equal(row[headers.indexOf('Advisory best-fit label')],bestFit?.label||'');
    assert.equal(row[headers.indexOf('Advisory best-fit rubric points')],bestFit?.points??'');
    assert.equal(row[headers.indexOf('Instructor score')],expectedInstructor);
    assert.equal(row[headers.indexOf('Model A score')],decisions[0][1]);assert.equal(row[headers.indexOf('Model D score')],decisions[3][1]);
    assert.equal(rows[2][headers.indexOf('Advisory best-fit rubric points')],'');
    assert.equal(requests.filter(request=>request.url==='/api/compare').length,1);
  }
  // Explicit model abstention is a successful response with no grade, not an
  // unavailable server or an assigned low score. Advisory review is independent.
  for (const variant of ['one','all','failure','withheld','missing-abstention-flag']) {
    const {test,get,result,pending,requests}=setup();
    test.state.models[0]=configEntry(test,1,{provider:'systemone',model:'laya-vega',endpoint:'http://127.0.0.1:1239/v1/systemone'});
    test.state.models[2]=configEntry(test,3,{provider:'systemone',model:'startlux-test',endpoint:'http://127.0.0.1:1236/v1/systemone'});
    test.state.models[3]=configEntry(test,4,{provider:'systemone',model:'d3-test',endpoint:'http://127.0.0.1:1238/v1/systemone'});
    test.state.explanationSettings={enabled:true,model:'qwen38-27b:q4_k_m'};
    const abstained={...result.criteria[0],status:'abstained',model_abstained:true,points:null,level_id:null,level_label:null,needs_review:true,review_reason:'Explicit uncertainty response.',top_choice:{id:'yes',label:'Demonstrated',points:9,probability:0.55},probabilities:[{id:'yes',label:'Demonstrated',points:9,probability:0.55},{id:'no',label:'Not demonstrated',points:0,probability:0.45}]};
    const assigned={...result.criteria[0],status:'suggested',model_abstained:false,points:9,level_id:'yes',level_label:'Demonstrated',confidence:0.9,probabilities:[]};
    const entries=test.state.models.map((model,index)=>({label:'Model '+index,ok:true,result:{...result,provider:'systemone',model:model.settings.model,status:index===0||variant==='all'?'abstained':'suggested',total:index===0||variant==='all'?null:9,criteria:[index===0||variant==='all'?{...abstained}:{...assigned}]}}));
    if(variant==='failure')entries[3]={label:'Failed local model',ok:false,error:'Local server unavailable'};
    if(variant==='withheld')entries[3].result={...entries[3].result,status:'review_required',total:null,criteria:[{...assigned,status:'review_required',points:null,level_id:null}]};
    if(variant==='missing-abstention-flag')entries[0].result.criteria[0].model_abstained=false;
    const originalResults=JSON.parse(JSON.stringify(entries));
    test.bindEvents();get('submission-text').value='Synthetic evidence for independent review.';
    const grading=test.grade();respond(pending(),{results:entries,comparison:[{id:'c',disagrees:variant==='all'?null:false,comparison_receipt:'signed-abstention'}],warnings:[]});await grading;
    const eligible=variant==='one'||variant==='all';
    assert.equal(requests.length,eligible?2:1,variant+' eligibility');
    const content=get('results-content'), blocks=content.querySelectorAll('.model-decision-block');
    if(variant!=='missing-abstention-flag'){
      assert.match(blocks[0].textContent,/Abstained — no score/);assert.doesNotMatch(blocks[0].textContent,/Review required/);
      assert.equal(blocks[0].querySelectorAll('.criterion-score').length,0);
      const diagnostics=blocks[0].querySelector('.probabilities');assert.notEqual(diagnostics.open,true,'Abstention diagnostics start collapsed');
      assert.match(diagnostics.textContent,/Diagnostic level probabilities/);assert.match(diagnostics.textContent,/not accepted ratings or a grade/);
      assert.equal(blocks[0].children.some(child=>child.className==='top-preference'),false,'Diagnostic top preference is not shown as a selected rating');
      assert.equal(content.querySelectorAll('.comparison-score')[0].textContent,'— / 9');
      assert.match(content.textContent,/The model responded; no total was assigned/);
    }
    if(!eligible){assert.equal(test.state.explanations.length,0);continue;}
    assert.equal(pending().url,'/api/explain');const body=JSON.parse(pending().options.body);
    assert.equal(body.decisions.length,4);assert.equal(body.decisions[0].abstained,true);assert.equal(body.decisions[0].level_id,null);assert.equal(body.decisions[0].points,null);
    assert.equal(body.decisions[0].endpoint,'http://127.0.0.1:1239/v1/systemone');
    assert.ok(body.decisions.every((row,index)=>row.ok&&row.abstained===(index===0||variant==='all')));
    assert.equal(test.state.explanations[0].mode,'abstention');assert.match(content.textContent,/independently reviewing which rubric level fits after a model abstained/);
    const instructor=content.querySelectorAll('input')[0];instructor.value='7';instructor.listeners.get('input')();
    respond(pending(),{status:'ok',mode:'abstention',verdict:'best_fit',criterion_id:'c',model:'qwen38-27b:q4_k_m',best_fit_level:{level_id:'yes',label:'Demonstrated',points:9},explanation:'The evidence supports this rubric level.',evidence:[],advisory_only:true});await tick();
    assert.match(content.textContent,/Independent advisory review after an abstention/);assert.doesNotMatch(content.textContent,/Agrees with the shared rating/);
    assert.equal(get('final-total').textContent,'7');
    const exported=test.exportResult();assert.deepEqual(JSON.parse(JSON.stringify(exported.results)),originalResults);assert.equal(exported.review.total,7);
    const rows=test.resultCsvRows(exported),headers=rows[0];
    assert.equal(rows[1][headers.indexOf('Model A status')],'abstained');assert.equal(rows[1][headers.indexOf('Model A score')],'');
    assert.equal(rows[2][headers.indexOf('Model A status')],'abstained');assert.equal(rows[2][headers.indexOf('Model A score')],'');
    assert.equal(rows[1][headers.indexOf('Explanation mode')],'abstention');assert.equal(rows[1][headers.indexOf('Advisory best-fit rubric points')],9);
  }
  {
    const {test,get,result}=setup();
    test.state.rubric.criteria.push({...test.state.rubric.criteria[0],id:'second',name:'Second criterion'});
    const abstained={...result.criteria[0],status:'abstained',model_abstained:true,points:null,level_id:null,level_label:null};
    const assigned={...result.criteria[0],id:'second',name:'Second criterion',status:'suggested',points:9,level_id:'yes',level_label:'Demonstrated',confidence:0.9,probabilities:[]};
    test.state.result={...result,rubric:test.state.rubric,max_points:18,total:null,status:'abstained',criteria:[abstained,assigned]};
    test.state.comparison={results:[{label:'Vega',ok:true,result:test.state.result}],comparison:[]};test.renderResults();
    const content=get('results-content');assert.equal(content.querySelector('.comparison-score').textContent,'— / 18');
    assert.equal(content.querySelectorAll('.criterion-score').length,1);assert.match(content.querySelector('.criterion-score').textContent,/9\/ 9/);
    assert.match(content.textContent,/Abstained on 1 of 2 criteria/);
  }

  // Suggest mode may show an app-derived probability preference while keeping
  // native abstention explicit and sending that abstention to advisory review.
  for (const [appPoints,otherPoints] of [[2,1],[2,2],[0,0]]) {
    const {test,get,result,pending,requests}=setup();
    const levels=[{id:'above',label:'Above',points:2,description:''},{id:'competent',label:'Competent',points:1,description:''},{id:'missing',label:'Missing',points:0,description:''}];
    test.state.rubric={title:'Synthetic rubric',instructions:'',criteria:[{id:'c',name:'Clarity',description:'Assess clear expression.',levels}]};
    test.state.models=[configEntry(test,1,{provider:'systemone',model:'laya-vega',endpoint:'http://127.0.0.1:1239/v1/systemone'}),configEntry(test,2,{provider:'systemone',model:'clef-test',endpoint:'http://127.0.0.1:1235/v1/systemone'}),configEntry(test,3,{provider:'systemone',model:'startlux-test',endpoint:'http://127.0.0.1:1236/v1/systemone'}),configEntry(test,4,{provider:'systemone',model:'d3-test',endpoint:'http://127.0.0.1:1238/v1/systemone'})];
    test.state.explanationSettings={enabled:true,model:'qwen38-27b:q4_k_m'};
    const chosen=levels.find(level=>level.points===appPoints),other=levels.find(level=>level.points===otherPoints);
    const probabilities=levels.map(level=>({...level,probability:appPoints===2?{above:.5307,competent:.4522,missing:.0171}[level.id]:{above:.0171,competent:.4522,missing:.5307}[level.id]}));
    const appRow={id:'c',name:'Clarity',max_points:2,status:'provisional',model_abstained:true,suggestion_source:'probability_preference',points:chosen.points,level_id:chosen.id,level_label:chosen.label,confidence:.5307,needs_review:true,review_reason:'Native model confidence rule was not met.',top_choice:{...chosen,probability:.5307},probabilities};
    const otherRow={...appRow,status:'suggested',model_abstained:false,suggestion_source:undefined,points:other.points,level_id:other.id,level_label:other.label,needs_review:false,confidence:.9};
    const entries=test.state.models.map((model,index)=>({label:'Model '+index,ok:true,result:{...result,rubric:test.state.rubric,max_points:2,total:index?otherPoints:appPoints,status:index?'suggested':'provisional',model:model.settings.model,provider:'systemone',criteria:[index?otherRow:appRow]}}));
    const original=JSON.parse(JSON.stringify(entries));test.bindEvents();get('submission-text').value='Synthetic evidence';
    const grading=test.grade();respond(pending(),{results:entries,comparison:[{id:'c',disagrees:appPoints!==otherPoints,comparison_receipt:'signed-native-abstention'}],warnings:[]});await grading;
    assert.equal(requests.length,2);assert.equal(pending().url,'/api/explain');
    const body=JSON.parse(pending().options.body);assert.equal(body.decisions[0].abstained,true);assert.equal(body.decisions[0].level_id,null);assert.equal(body.decisions[0].points,null,'App suggestion must not become a native decision in the explanation');
    assert.ok(body.decisions.slice(1).every(row=>row.abstained===false&&row.points===otherPoints));
    assert.equal(test.state.explanations[0].mode,'abstention');
    const content=get('results-content'),block=content.querySelectorAll('.model-decision-block')[0];
    assert.equal(block.querySelector('.criterion-score').textContent,`${appPoints}/ 2`);assert.match(block.textContent,/App suggestion · model abstained/);assert.doesNotMatch(block.textContent,/Abstained — no score/);
    assert.equal(block.children.some(child=>child.className==='provisional-reason'),false,'Native warning is kept in the collapsed details');
    const diagnostics=block.querySelector('.probabilities');assert.notEqual(diagnostics.open,true);assert.match(diagnostics.textContent,/Native model confidence rule was not met/);
    assert.equal(content.querySelectorAll('.comparison-score')[0].textContent,`${appPoints} / 2`);assert.match(content.textContent,/Provisional app suggestion/);
    assert.match(content.querySelectorAll('.comparison-total')[0].textContent,/native model abstained on 1 of 1 criteria/);
    assert.match(content.querySelector('.result-card-head').textContent,/1 model abstained/,'Suggestion mode retains the criterion native-abstention count');
    assert.match(content.textContent,/Suggested rubric levels differ on [01] of 1 comparable criterion\./);
    if(appPoints===otherPoints){assert.match(content.textContent,/Suggested rubric levels agree/);assert.doesNotMatch(content.textContent,/All 4 models agree/);}
    else {assert.match(content.textContent,/Suggested rubric levels differ among 4 available models/);assert.doesNotMatch(content.textContent,/Disagreement among 4 available models/);}
    const instructor=content.querySelectorAll('input')[0];instructor.value='0.5';instructor.listeners.get('input')();
    respond(pending(),{status:'ok',mode:'abstention',verdict:'best_fit',criterion_id:'c',model:'qwen38-27b:q4_k_m',best_fit_level:{level_id:'competent',label:'Competent',points:1},explanation:'An independent advisory interpretation.',evidence:[],advisory_only:true});await tick();
    assert.equal(get('final-total').textContent,'0.5');
    const exported=test.exportResult();assert.deepEqual(JSON.parse(JSON.stringify(exported.results)),original,'Advisory review preserves app and model scores');
    const rows=test.resultCsvRows(exported),headers=rows[0];assert.equal(rows[1][headers.indexOf('Model A status')],'provisional_after_abstention');assert.equal(rows[1][headers.indexOf('Model A score')],appPoints);assert.equal(rows[2][headers.indexOf('Model A status')],'provisional_after_abstention');assert.equal(rows[2][headers.indexOf('Model A score')],appPoints);assert.equal(rows[1][headers.indexOf('Model B score')],otherPoints);assert.equal(rows[1][headers.indexOf('Explanation mode')],'abstention');
  }

  // Mixed native ratings and app suggestions retain totals and distinguish
  // suggestion comparisons without labeling ordinary native ratings as abstentions.
  for(const appSuggestion of [true,false]) {
    const {test,get,result}=setup();
    test.state.rubric.criteria.push({...test.state.rubric.criteria[0],id:'second',name:'Second criterion'});
    const first={...result.criteria[0],status:appSuggestion?'provisional':'suggested',model_abstained:appSuggestion,suggestion_source:appSuggestion?'probability_preference':undefined,points:9,level_id:'yes',level_label:'Demonstrated',needs_review:appSuggestion};
    const second={...result.criteria[0],id:'second',name:'Second criterion',status:'suggested',points:9,level_id:'yes',level_label:'Demonstrated',needs_review:false};
    const firstResult={...result,rubric:test.state.rubric,max_points:18,total:18,status:appSuggestion?'provisional':'suggested',criteria:[first,second]};
    const secondResult={...firstResult,total:9,criteria:[{...first,status:'suggested',model_abstained:false,suggestion_source:undefined,points:0,level_id:'no',level_label:'Not demonstrated',needs_review:false},second]};
    const entries=[{label:'First model',ok:true,result:firstResult},{label:'Second model',ok:true,result:secondResult}];
    const before=JSON.stringify(entries);
    test.state.result=firstResult;test.state.comparison={results:entries,comparison:[{id:'c',disagrees:true},{id:'second',disagrees:false}]};test.renderResults();
    const content=get('results-content'),totals=content.querySelectorAll('.comparison-total'),cards=content.querySelectorAll('.result-card');
    assert.equal(totals[0].querySelector('.comparison-score').textContent,'18 / 18');
    assert.equal(totals[1].querySelector('.comparison-score').textContent,'9 / 18');
    assert.match(cards[1].textContent,/All 2 models agree/,'Unrelated native-only criterion uses native comparison language');
    if(appSuggestion) {
      assert.match(totals[0].textContent,/native model abstained on 1 of 2 criteria/);
      assert.match(totals[0].textContent,/total includes provisional app suggestions/);
      assert.match(cards[0].textContent,/Suggested rubric levels differ among 2 available models/);
      assert.match(content.textContent,/Suggested rubric levels differ on 1 of 2 comparable criteria\./);
      assert.match(content.textContent,/Provisional app suggestions after abstention are included/);
    } else {
      assert.doesNotMatch(totals[0].textContent,/abstained|Provisional app/);
      assert.match(cards[0].textContent,/Disagreement among 2 available models/);
      assert.match(content.textContent,/Rubric levels differ on 1 of 2 comparable criteria\./);
      assert.doesNotMatch(content.textContent,/Provisional app suggestions after abstention are included/);
    }
    assert.equal(JSON.stringify(entries),before,'Comparison language never changes original scores');
  }

  // Different rubric levels can carry equal points. Comparison language must
  // describe the level disagreement, including app suggestions after abstention.
  for(const appSuggestion of [true,false]) {
    const {test,get,result}=setup();
    test.state.rubric.criteria[0].levels.push({id:'alternative',label:'Alternative achievement',points:9,description:'A different achievement at the same point value.'});
    const first={...result.criteria[0],status:appSuggestion?'provisional':'suggested',model_abstained:appSuggestion,suggestion_source:appSuggestion?'probability_preference':undefined,points:9,level_id:'yes',level_label:'Demonstrated',needs_review:appSuggestion};
    const other={...first,status:'suggested',model_abstained:false,suggestion_source:undefined,level_id:'alternative',level_label:'Alternative achievement',needs_review:false};
    const entries=[first,other].map((row,index)=>({label:'Model '+index,ok:true,result:{...result,status:row.status,criteria:[row]}}));
    const before=JSON.stringify(entries);test.state.result=entries[0].result;
    test.state.comparison={results:entries,comparison:[{id:'c',disagrees:true}]};test.renderResults();
    const content=get('results-content'),head=content.querySelector('.result-card-head');
    assert.deepEqual(content.querySelectorAll('.comparison-score').map(score=>score.textContent),['9 / 9','9 / 9']);
    assert.match(content.textContent,/rubric levels differ on 1 of 1 comparable criterion\./i);
    assert.doesNotMatch(head.textContent,/scores differ|scores agree|levels agree/);
    if(appSuggestion){assert.match(head.textContent,/Suggested rubric levels differ among 2 available models/);assert.match(head.textContent,/1 model abstained/);}
    else assert.match(head.textContent,/Disagreement among 2 available models/);
    assert.equal(JSON.stringify(entries),before,'Equal-point level disagreements leave scores unchanged');
  }

  // Visual recognition is review-only until an explicit, checked append action.
  {
    const {test,get,result,pending,requests}=setup();test.bindEvents();
    const file={name:'synthetic-diagram.pdf',size:100};
    const preview={image_data_url:'data:image/png;base64,AAAA',width:120,height:80,index:1,count:3,source_label:'synthetic-diagram.pdf · page 1',warnings:['<img src=x onerror=alert(1)> is plain text']};
    const comparison={results:[{label:'A',ok:true,result},{label:'B',ok:true,result}],comparison:[]};
    test.state.result=result;test.state.comparison=comparison;test.state.overrides={c:{points:7,note:'Instructor note'}};
    get('submission-text').value='Existing synthetic response.';
    const preparing=test.prepareVision(file);
    assert.equal(pending().url,'/api/vision/prepare');assert.equal(pending().options.body.get('file'),file);assert.equal(pending().options.body.get('index'),'1');
    assert.equal(get('grade-button').disabled,true);
    respond(pending(),preview);await preparing;
    assert.equal(get('vision-image').src,preview.image_data_url);assert.equal(get('vision-preview').hidden,false);
    assert.equal(get('vision-warnings').querySelectorAll('img').length,0);assert.match(get('vision-warnings').textContent,/<img/);
    assert.equal(test.state.result,result);assert.equal(test.state.comparison,comparison);assert.equal(test.state.overrides.c.points,7);
    const analyzing=test.analyzeVision();
    assert.equal(pending().url,'/api/vision/analyze');
    assert.deepEqual(JSON.parse(pending().options.body),{image_data_url:preview.image_data_url,model:'openbmb/minicpm-v4.7:1b',detailed_crops:true,transcribe:true});
    const count=requests.length;await test.grade();assert.equal(requests.length,count,'Grading waits for the current vision request');
    respond(pending(),{model:'openbmb/minicpm-v4.7:1b',transcription:'<script>student text</script>',description:'A points to B.',uncertainties:['<img src=evil> uncertain label']});await analyzing;
    assert.equal(get('vision-transcription').value,'<script>student text</script>');assert.equal(get('vision-uncertainties').querySelectorAll('img').length,0);
    assert.equal(test.state.result,result);assert.equal(test.state.comparison,comparison);assert.equal(test.state.overrides.c.points,7,'Recognition leaves original instructor scores unchanged');
    assert.equal(get('submission-text').value,'Existing synthetic response.');
    test.appendVision();assert.equal(get('submission-text').value,'Existing synthetic response.','Unchecked analysis cannot enter grading input');
    get('vision-reviewed').checked=true;get('vision-reviewed').listeners.get('change')();assert.equal(get('vision-append').disabled,false);
    get('vision-description').value='A points to C.';get('vision-description').listeners.get('input')();assert.equal(get('vision-reviewed').checked,false,'Any edit must be reviewed again');
    get('vision-reviewed').checked=true;get('vision-reviewed').listeners.get('change')();test.appendVision();
    assert.match(get('submission-text').value,/^Existing synthetic response\./);assert.match(get('submission-text').value,/Reviewed image evidence: synthetic-diagram\.pdf · page 1/);
    assert.match(get('submission-text').value,/AI-assisted visual description \(reviewed\):\nA points to C\./);
    assert.match(get('submission-text').value,/Recognition uncertainties to consider/);assert.equal(test.state.result,null);assert.equal(test.state.comparison,null);
    const appended=get('submission-text').value;get('vision-reviewed').checked=true;test.appendVision();assert.equal(get('submission-text').value,appended,'Repeated append clicks do not duplicate evidence');
    get('vision-index').value='2';const nextPage=get('vision-show-page').listeners.get('click')();assert.equal(pending().options.body.get('index'),'2');assert.equal(test.state.vision.analysis,null);assert.equal(get('vision-transcription').value,'');
    respond(pending(),{...preview,index:2,source_label:'synthetic-diagram.pdf · page 2'});await nextPage;
    assert.equal(get('vision-index').value,'2');assert.equal(get('submission-text').value,appended,'Changing the preview leaves already reviewed evidence alone');
    const settings=test.workspaceSnapshot();assert.equal(settings.vision_settings.model,'openbmb/minicpm-v4.7:1b');assert.doesNotMatch(JSON.stringify(settings),/synthetic-diagram|A points|image_data_url|student text|uncertain label/);
    assert.throws(()=>test.normalizeWorkspace({...settings,vision_settings:{...settings.vision_settings,image_data_url:preview.image_data_url}}),/installed local Ollama vision model/);
    const html=fs.readFileSync(require('node:path').join(__dirname,'../grader/static/index.html'),'utf8');
    assert.match(html,/<details id="vision-panel" class="vision-panel">/,'Visual content starts collapsed');
    assert.match(html,/Windows, Linux, and macOS setup/);assert.doesNotMatch(html,/images are ignored|TEXT ONLY/);
  }
  // Late prepare/analyze responses cannot restore a cleared or replaced student's image.
  for(const phase of ['prepare','analyze'])for(const action of ['next','pagehide','replace','model-change','detail-change','reset']) {
    const {test,get,pending,windowEvents}=setup();test.bindEvents();
    test.state.defaults={rubric:test.state.rubric,models:test.state.models,explanationSettings:test.state.explanationSettings,visionSettings:{model:'openbmb/minicpm-v4.7:1b'}};
    const file={name:'synthetic.png',size:10},preview={image_data_url:'data:image/png;base64,AAAA',width:20,height:20,index:1,count:1,source_label:'synthetic.png',warnings:[]};
    let request=test.prepareVision(file);
    if(phase==='analyze'){respond(pending(),preview);await request;request=test.analyzeVision();}
    const oldRequest=pending();let replacement;
    if(action==='next')test.clearSubmission();
    if(action==='pagehide')windowEvents.get('pagehide')();
    if(action==='replace')replacement=test.prepareVision({name:'replacement.webp',size:20});
    if(action==='model-change'){get('vision-model').value='qwen3.5:2b-q4_K_M';get('vision-model').listeners.get('input')();}
    if(action==='detail-change'){get('vision-detailed-crops').checked=false;get('vision-detailed-crops').listeners.get('change')();}
    if(action==='reset')get('forget-workspace').listeners.get('click')();
    assert.equal(oldRequest.options.signal.aborted,true,`${phase}/${action}: old local request is aborted`);
    respond(oldRequest,phase==='prepare'?preview:{model:'old',transcription:'STALE IMAGE TEXT',description:'STALE DIAGRAM',uncertainties:['STALE']});await request;
    assert.equal(test.state.vision.analysis,null);assert.equal(get('vision-transcription').value,'');assert.equal(get('vision-description').value,'');assert.equal(get('submission-text').value,'');
    if(['next','pagehide','reset'].includes(action)){assert.equal(test.state.vision.file,null);assert.equal(test.state.vision.prepared,null);assert.equal(get('vision-image').src,'');assert.equal(get('vision-status').textContent,'');}
    if(action==='replace'){assert.equal(test.state.vision.busy,true,'Old finally does not reset a newer request');respond(pending(),{...preview,source_label:'replacement.webp'});await replacement;assert.match(get('vision-source').textContent,/replacement.webp/);}
  }
  {
    const {test,get,pending,requests}=setup();test.bindEvents();
    await test.prepareVision({name:'too-large.png',size:15*1024*1024+1});await test.prepareVision({name:'unsafe.svg',size:100});assert.equal(requests.length,0);
    get('vision-file').files=[{name:'a.png',size:10},{name:'b.png',size:10}];await get('vision-file').listeners.get('change')();assert.equal(requests.length,0);assert.match(get('vision-status').textContent,/one image or document/);
    for(const unsafe of ['https://remote.example/image.png','data:image/svg+xml;base64,AAAA','javascript:alert(1)']){
      const preparing=test.prepareVision({name:'synthetic.png',size:10});respond(pending(),{image_data_url:unsafe,index:1,count:1});await preparing;
      assert.equal(test.state.vision.prepared,null);assert.equal(get('vision-image').src,'');assert.match(get('vision-status').textContent,/invalid image preview/);
    }
    const preparing=test.prepareVision({name:'synthetic.png',size:10});respond(pending(),{image_data_url:'data:image/png;base64,AAAA',index:1,count:1,width:20,height:20,warnings:[]});await preparing;
    const analyzing=test.analyzeVision();respond(pending(),{error:'Install the selected local vision model first.'},false);await analyzing;
    assert.equal(test.state.vision.analysis,null);assert.equal(get('submission-text').value,'');assert.match(get('vision-status').textContent,/Install/);assert.equal(get('vision-append').disabled,true);
    get('vision-model').value='https://remote.example/model';get('vision-model').listeners.get('input')();const count=requests.length;await test.analyzeVision();assert.equal(requests.length,count);
    assert.match(get('vision-status').textContent,/installed local vision model/);
  }
  // One normal document upload extracts text and reuses its File for detected visuals.
  for(const extension of ['pdf','docx']){
    const {test,get,pending,requests}=setup();test.bindEvents();
    const file={name:`mixed.${extension}`,size:200};
    const visualItems=[{index:2,label:'Page / image 2: synthetic chart'},{index:4,label:'<script>Page / image 4</script>'}];
    get('submission-file').files=[file];
    const importing=get('submission-file').listeners.get('change')();
    assert.equal(pending().url,'/api/extract');assert.equal(pending().options.body.get('file'),file);assert.equal(pending().options.body.get('detect_visuals'),'true');
    respond(pending(),{text:'Extracted synthetic document text.',filename:file.name,visuals:visualItems,visual_count:5,warnings:[]});await tick();
    assert.equal(requests.length,2);assert.equal(pending().url,'/api/vision/prepare');assert.equal(pending().options.body.get('file'),file,'Automatic preview reuses the original upload object');assert.equal(pending().options.body.get('index'),'2');
    respond(pending(),{image_data_url:'data:image/png;base64,AAAA',width:20,height:20,index:2,count:5,source_label:file.name+' page / image 2',warnings:[]});await importing;
    assert.equal(get('submission-text').value,'Extracted synthetic document text.');assert.equal(get('vision-panel').open,true);assert.equal(get('vision-detected').hidden,false);assert.equal(test.state.vision.file,file);
    assert.equal(get('vision-detected-select').children.length,2);assert.equal(get('vision-detected-select').querySelectorAll('script').length,0);
    assert.equal(requests.filter(request=>request.url==='/api/vision/analyze').length,0,'Detection never silently starts inference');
    get('vision-detected-select').value='4';const switching=get('vision-detected-select').listeners.get('change')();assert.equal(pending().options.body.get('file'),file);assert.equal(pending().options.body.get('index'),'4');
    respond(pending(),{image_data_url:'data:image/png;base64,AAAA',width:20,height:20,index:4,count:5,source_label:file.name+' page / image 4',warnings:[]});await switching;
    assert.equal(test.state.vision.detected.length,2);assert.equal(get('vision-detected-select').value,'4');
    const settings=test.workspaceSnapshot();assert.equal(settings.vision_settings.auto_detect,true);assert.doesNotMatch(JSON.stringify(settings),/mixed\.|synthetic chart|Extracted synthetic|image_data_url/);
    test.clearSubmission();assert.equal(test.state.vision.detected.length,0);assert.equal(get('vision-detected-select').children.length,0);assert.equal(get('vision-detected').hidden,true);assert.equal(test.state.vision.file,null);
  }
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();test.renderSettings();
    get('vision-auto-detect').checked=false;get('vision-auto-detect').listeners.get('change')();assert.equal(test.state.visionSettings.auto_detect,false);assert.equal(test.workspaceSnapshot().vision_settings.auto_detect,false);
    const old=test.workspaceSnapshot();delete old.vision_settings.auto_detect;assert.equal(test.normalizeWorkspace(old).vision_settings.auto_detect,true,'Older model-only configuration enables the new default');
    assert.throws(()=>test.normalizeWorkspace({...old,vision_settings:{...old.vision_settings,auto_detect:'yes'}}),/enabled or disabled/);
    const importing=test.extractFile({name:'opt-out.pdf',size:100},'submission');assert.equal(pending().options.body.get('detect_visuals'),'false');respond(pending(),{text:'Text only by choice.',visuals:[{index:1,label:'Must not prepare'}],warnings:[]});await importing;
    assert.equal(requests.length,1);assert.equal(test.state.vision.file,null);assert.equal(get('submission-text').value,'Text only by choice.');
    test.state.result=result;const revision=test.state.revision;
    const file={name:'standalone.webp',size:100};get('submission-file').files=[file];const imageImport=get('submission-file').listeners.get('change')();
    assert.equal(pending().url,'/api/vision/prepare','Standalone image uses the same main picker');respond(pending(),{image_data_url:'data:image/png;base64,AAAA',width:20,height:20,index:1,count:1,source_label:file.name,warnings:[]});await imageImport;
    assert.equal(test.state.result,result);assert.equal(test.state.revision,revision);assert.equal(get('submission-text').value,'Text only by choice.','An image draft does not overwrite existing text');assert.equal(get('vision-panel').open,true);
    assert.equal(requests.filter(request=>request.url==='/api/extract').length,1);
  }
  for(const action of ['edit','next','pagehide','opt-out']){
    const {test,get,pending,requests,windowEvents}=setup();test.bindEvents();
    const importing=test.extractFile({name:'stale.pdf',size:100},'submission');
    if(action==='edit'){get('submission-text').value='Newer text';get('submission-text').listeners.get('input')();}
    if(action==='next')test.clearSubmission();
    if(action==='pagehide')windowEvents.get('pagehide')();
    if(action==='opt-out'){get('vision-auto-detect').checked=false;get('vision-auto-detect').listeners.get('change')();}
    respond(pending(),{text:'Old extracted text',visuals:[{index:1,label:'Stale chart'}],warnings:[]});await importing;
    assert.equal(requests.length,1,`${action}: no late automatic preview starts`);assert.equal(test.state.vision.file,null);assert.equal(test.state.vision.detected.length,0);
    if(action==='edit')assert.equal(get('submission-text').value,'Newer text');
    if(['next','pagehide'].includes(action))assert.equal(get('submission-text').value,'');
  }
  // PDF native text is never sent to vision or overwritten by its recognition draft.
  for(const nativeImported of [true,false]) {
    const {test,get,pending,result}=setup();test.bindEvents();
    const file={name:'synthetic-vector.pdf',size:200};
    const native='SELECT * FROM teams WHERE team_id = ?;  \n\n';
    const preview={image_data_url:'data:image/png;base64,AAAA',width:2200,height:1800,index:2,count:3,image_index:0,image_count:0,kind:'pdf_vectors',native_text:native,source_label:'synthetic-vector.pdf · page 2',warnings:[]};
    get('submission-text').value=nativeImported?native:'Unchanged original text.  \n';
    const originalText=get('submission-text').value;
    test.state.result=result;test.state.overrides={c:{points:8,note:'Keep this score'}};const revision=test.state.revision;
    const preparing=test.prepareVision(file,2,[],0,nativeImported);respond(pending(),preview);await preparing;
    assert.equal(get('vision-native-text').value,native);assert.equal(get('vision-native').hidden,false);
    const analyzing=test.analyzeVision(),payload=JSON.parse(pending().options.body);
    assert.equal(payload.transcribe,false);assert.equal(payload.detailed_crops,true);assert.equal(payload.native_text,undefined);assert.doesNotMatch(JSON.stringify(payload),/SELECT|team_id/);
    const view={label:'Overview',bounds:[0,0,2200,1800],transcription:'WRONG OCR 7',description:'Two linked nodes.',uncertainties:[]};
    respond(pending(),{model:'local',transcription:'WRONG OCR 7',description:'Two linked nodes.',uncertainties:[],views:[view],view_count:1});await analyzing;
    assert.equal(get('vision-transcription-field').hidden,true);assert.equal(get('vision-transcription').value,'');
    assert.equal(get('submission-text').value,originalText);assert.equal(test.state.result,result);assert.equal(test.state.overrides.c.points,8);assert.equal(test.state.revision,revision);
    assert.doesNotMatch(get('vision-view-results').textContent,/WRONG OCR/);assert.equal(get('vision-view-results').children.length,1);
    get('vision-reviewed').checked=true;test.appendVision();
    const appended=get('submission-text').value;
    assert.ok(appended.startsWith(originalText+'\n\n'),'Appending preserves every character of the existing native text, including trailing whitespace');
    assert.equal(appended.split('team_id = ?').length-1,1,'Native text appears exactly once');
    assert.doesNotMatch(appended,/WRONG OCR/);assert.match(appended,/Two linked nodes/);
    if(!nativeImported){assert.match(appended,/Native PDF text \(verbatim\):/);assert.ok(appended.includes(native));}
    else assert.doesNotMatch(appended,/Native PDF text \(verbatim\):/);
    assert.equal(test.state.result,null,'Only explicit reviewed append invalidates outdated grades');
    test.clearSubmission();assert.equal(get('vision-native-text').value,'');assert.equal(get('vision-native').hidden,true);assert.equal(get('vision-view-results').children.length,0);assert.equal(test.state.vision.nativeImported,false);
  }
  // Two embedded images on one PDF page remain distinct through automatic/manual selection.
  {
    const {test,get,pending}=setup();test.bindEvents();
    const file={name:'synthetic-multi-image.pdf',size:300};
    const visuals=[{index:2,image_index:1,kind:'pdf_image',label:'Page 2 · image 1'},{index:2,image_index:2,kind:'pdf_image',label:'Page 2 · image 2'},{index:3,image_index:0,kind:'pdf_vectors',label:'Page 3 · diagram'}];
    const importing=test.extractFile(file,'submission');
    respond(pending(),{text:'Native SQL: SELECT ?;\n',filename:file.name,visuals,warnings:[]});await tick();
    assert.equal(pending().options.body.get('index'),'2');assert.equal(pending().options.body.get('image_index'),'1');
    const preview={image_data_url:'data:image/png;base64,AAAA',width:1800,height:1000,index:2,count:3,image_index:1,image_count:2,kind:'pdf_image',native_text:'Native SQL: SELECT ?;',source_label:'Page 2 · image 1',warnings:[]};
    respond(pending(),preview);await importing;
    assert.equal(get('vision-detected-select').value,'2:1');assert.equal(get('vision-image-index').value,'1');assert.equal(get('vision-image-controls').hidden,false);
    assert.equal(get('vision-image-index').children.length,3);assert.equal(test.state.vision.nativeImported,true);
    get('vision-detected-select').value='2:2';const choosing=get('vision-detected-select').listeners.get('change')();
    assert.equal(pending().options.body.get('index'),'2');assert.equal(pending().options.body.get('image_index'),'2');assert.equal(pending().options.body.get('file'),file);
    respond(pending(),{...preview,image_index:2,source_label:'Page 2 · image 2'});await choosing;
    assert.equal(get('vision-image-index').value,'2');assert.equal(test.state.vision.nativeImported,true);
    get('vision-image-index').value='0';const page=get('vision-image-index').listeners.get('change')();
    assert.equal(pending().options.body.get('image_index'),'0');respond(pending(),{...preview,image_index:0,kind:'pdf_vectors'});await page;
    assert.equal(get('submission-text').value,'Native SQL: SELECT ?;\n');
    get('vision-detailed-crops').checked=false;get('vision-detailed-crops').listeners.get('change')();
    const settings=test.workspaceSnapshot();assert.equal(settings.vision_settings.detailed_crops,false);
    const old=JSON.parse(JSON.stringify(settings));delete old.vision_settings.detailed_crops;assert.equal(test.normalizeWorkspace(old).vision_settings.detailed_crops,true);
    assert.throws(()=>test.normalizeWorkspace({...settings,vision_settings:{...settings.vision_settings,detailed_crops:'yes'}}),/enabled or disabled/);
    test.applyWorkspace({...settings,vision_settings:{...settings.vision_settings,detailed_crops:true}});test.renderSettings();assert.equal(get('vision-detailed-crops').checked,true);
    const analyzing=test.analyzeVision();respond(pending(),{model:'local',transcription:'',description:'A diagram.',uncertainties:[],views:[{label:'<script>Crop 1</script>',bounds:[0,0,900,600],transcription:'',description:'<img src=x>',uncertainties:[]}],view_count:1});await analyzing;
    assert.equal(get('vision-view-results').querySelectorAll('script').length,0);assert.equal(get('vision-view-results').querySelectorAll('img').length,0);assert.match(get('vision-view-results').textContent,/<img src=x>/);
  }
  // Failed crop content is never evidence; successful views remain drafts with explicit partial status.
  for(const invalidPartial of [false,true]) {
    const {test,get,pending,result}=setup();test.bindEvents();
    get('submission-text').value='Existing native text.';test.state.result=result;
    test.state.overrides={c:{points:8,note:'Keep'}};const revision=test.state.revision;
    const preparing=test.prepareVision({name:'synthetic.png',size:200},1);
    respond(pending(),{image_data_url:'data:image/png;base64,AAAA',width:1000,height:700,index:1,count:1,source_label:'Synthetic',warnings:[]});await preparing;
    const analyzing=test.analyzeVision();
    const warning='Recognition failed; this is not missing student work.';
    respond(pending(),{model:'local',transcription:'Completed text',description:'A visible node.',uncertainties:[warning],incomplete_views:1,views:[
      {label:'Whole image',bounds:[0,0,1000,700],transcription:'Completed text',description:'A visible node.',uncertainties:[],status:'complete'},
      {label:'Detail',bounds:[0,0,560,400],transcription:invalidPartial?'Unvalidated content':'',description:'',uncertainties:[warning],status:'incomplete',error:warning}
    ]});await analyzing;
    assert.equal(get('submission-text').value,'Existing native text.');assert.equal(test.state.result,result);assert.equal(test.state.overrides.c.points,8);assert.equal(test.state.revision,revision);
    if(invalidPartial){assert.equal(test.state.vision.analysis,null);assert.match(get('vision-status').textContent,/invalid partial/);}
    else {assert.match(get('vision-status').textContent,/Partial reading: 1 of 2/);assert.match(get('vision-view-results').textContent,/Could not read this view/);assert.equal(get('vision-transcription').value,'Completed text');assert.equal(get('vision-reviewed').checked,false);}
  }
  // Source uploads preserve code and select static review without invoking vision.
  {
    const {test,get,pending,requests,windowEvents}=setup();test.bindEvents();
    const source='    # Keep leading indentation\n    print("<script>literal</script>")\t\n\n';
    const importing=test.extractFile({name:'snippet.py',size:source.length},'submission');
    assert.equal(pending().url,'/api/extract');
    assert.equal(pending().options.body.get('detect_visuals'),'false');
    respond(pending(),{filename:'snippet.py',text:source,submission_type:'code',language:'Python',warnings:[]});await importing;
    assert.equal(requests.length,1,'Code imports never trigger image preparation or model inference');
    assert.equal(get('submission-text').value,source);
    assert.equal(get('submission-code').checked,true);
    assert.equal(get('submission-text').attributes.wrap,'off');
    assert.match(get('grading-status').textContent,/Source code imported/);
    const ordinary=test.extractFile({name:'essay.txt',size:5},'submission');
    respond(pending(),{filename:'essay.txt',text:'Essay',warnings:[]});await ordinary;
    assert.equal(get('submission-code').checked,false);
    assert.equal(get('submission-text').attributes.wrap,'soft');
    get('submission-code').checked=true;get('submission-code').listeners.get('change')();
    test.clearSubmission();assert.equal(get('submission-code').checked,false);
    get('submission-code').checked=true;get('submission-code').listeners.get('change')();
    windowEvents.get('pagehide')();assert.equal(get('submission-code').checked,false);
    assert.equal(get('submission-text').value,'');
    const html=fs.readFileSync(require('node:path').join(__dirname,'../grader/static/index.html'),'utf8');
    const accept=html.match(/id="submission-file"[^>]*accept="([^"]+)"/)[1].split(',');
    for(const extension of ['.py','.java','.cpp','.js','.cjs','.mjs','.sql'])assert.ok(accept.includes(extension));
    assert.ok(!accept.includes('.ipynb'));
  }
  // The code mode and original whitespace travel together to grading and explanations.
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();
    test.state.explanationSettings={enabled:true,model:'local-explainer'};
    test.state.rubric.criteria[0].levels.splice(1,0,{id:'partial',label:'Partial',points:6,description:''});
    const source='    return values[index];\n\t';
    get('submission-text').value=source;
    get('submission-code').checked=true;get('submission-code').listeners.get('change')();
    const grading=test.grade(),sent=JSON.parse(pending().options.body);
    assert.equal(sent.submission_type,'code');assert.equal(sent.text,source);
    const entries=sent.models.map(settings=>({label:settings.model,ok:true,result:{...result,model:settings.model,provider:settings.provider,total:6,criteria:[{...result.criteria[0],level_id:'partial',level_label:'Partial',points:6,confidence:0.9}]}}));
    respond(pending(),{results:entries,comparison:[{id:'c',disagrees:false,comparison_receipt:'code-receipt'}]});await grading;
    assert.equal(requests.length,2);assert.equal(pending().url,'/api/explain');
    const explanation=JSON.parse(pending().options.body);
    assert.equal(explanation.submission_type,'code');assert.equal(explanation.text,source);
    const revision=test.state.revision;
    get('submission-code').checked=false;get('submission-code').listeners.get('change')();
    assert.equal(test.state.revision,revision+1);assert.equal(test.state.result,null);assert.equal(test.state.comparison,null);
    assert.equal(get('submission-text').value,source,'Changing review mode does not rewrite source');
    respond(pending(),{status:'ok',mode:'agreement',verdict:'agree',criterion_id:'c',explanation:'Late code review',evidence:[],model:'local-explainer'});await tick();
    assert.equal(test.state.explanationContext,null);assert.equal(get('results-content').children.length,0);
    const ordinary=test.grade();assert.equal(JSON.parse(pending().options.body).submission_type,'text');
    respond(pending(),{results:sent.models.map(()=>({ok:false,error:'Synthetic unavailable'})),comparison:[]});await ordinary;
  }
  // Docker tests are an explicit, separate local action; never a side effect of source import or Grade.
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();
    const html=fs.readFileSync(require('node:path').join(__dirname,'../grader/static/index.html'),'utf8');
    assert.match(html,/<details id="autograde-panel"[^>]*hidden>/);
    assert.doesNotMatch(html.match(/<details id="autograde-panel"[^>]*>/)[0],/\bopen\b/,'Optional code tests start collapsed');
    get('autograde-panel').open=true;get('autograde-panel').listeners.get('toggle')();
    assert.equal(requests.length,0,'A hidden, non-code pane cannot check Docker');
    get('submission-code').checked=true;get('submission-code').listeners.get('change')();
    assert.equal(requests.length,0,'Selecting code review does not launch Docker or fetch a catalog');
    assert.equal(get('autograde-panel').hidden,false);
    const checking=get('autograde-panel').listeners.get('toggle')();
    assert.equal(pending().url,'/api/autograde/runtimes');
    const runtime={id:'python',label:'Python',image:'python:3.12-slim',source_filename:'main.py',test_template:'assert student.add(1, 2) == 3\n',installed:true};
    respond(pending(),{available:true,message:'Local Docker ready',runtimes:[runtime]});await checking;
    assert.equal(get('autograde-runtime').value,'python');assert.equal(get('autograde-filename').value,'main.py');
    assert.equal(get('autograde-tests').value,'','Metadata checks never overwrite instructor tests');
    get('autograde-template').listeners.get('click')();assert.equal(get('autograde-tests').value,runtime.test_template);
    const source='def add(a, b):\n    return a + b\n\n';
    get('submission-text').value=source;get('submission-text').listeners.get('input')();get('autograde-timeout').value='15';
    test.state.result=result;test.state.comparison={results:[{ok:true,label:'A',result}],comparison:[]};test.state.overrides={c:{points:8,note:'Existing review'}};
    const before=JSON.stringify({result:test.state.result,comparison:test.state.comparison,overrides:test.state.overrides,revision:test.state.revision});
    const running=get('autograde-run').listeners.get('click')();
    assert.equal(pending().url,'/api/autograde/run');
    assert.deepEqual(JSON.parse(pending().options.body),{runtime_id:'python',source_filename:'main.py',source_code:source,test_code:runtime.test_template,timeout_seconds:15});
    assert.equal(get('autograde-run').disabled,true);
    await test.runAutograde();assert.equal(requests.length,2,'A duplicate click cannot start another test run');
    respond(pending(),{status:'passed',exit_code:0,stdout:'<img src=x onerror=alert(1)>\nOK',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(get('autograde-result').hidden,false);assert.equal(get('autograde-stdout').textContent,'<img src=x onerror=alert(1)>\nOK');assert.equal(get('autograde-stdout').children.length,0,'Program output is rendered as inert text');
    assert.equal(JSON.stringify({result:test.state.result,comparison:test.state.comparison,overrides:test.state.overrides,revision:test.state.revision}),before,'Docker results cannot alter model or instructor scores');
    assert.ok(!('autograde' in test.exportResult()),'Runtime evidence does not silently alter grade exports');
    get('autograde-filename').value='student-specific.py';test.clearSubmission();assert.equal(get('autograde-filename').value,runtime.source_filename,'Next student clears the prior source filename');assert.equal(test.state.autograde.result,null);assert.equal(get('autograde-result').hidden,true);assert.equal(get('autograde-stdout').textContent,'');assert.equal(get('autograde-tests').value,runtime.test_template,'Instructor tests remain for the next student');
  }
  for(const action of ['source','tests','filename','timeout','mode','next','pagehide']) {
    const {test,get,pending,windowEvents}=setup();test.bindEvents();
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'python',label:'Python',installed:true}];
    get('autograde-runtime').value='python';get('autograde-filename').value='main.py';get('autograde-timeout').value='1';get('autograde-tests').value='assert True';get('submission-text').value='print(1)';get('submission-code').checked=true;
    const running=test.runAutograde(),request=pending();
    if(action==='source')get('submission-text').listeners.get('input')();
    if(['tests','filename','timeout'].includes(action))get('autograde-'+action).listeners.get('input')();
    if(action==='mode'){get('submission-code').checked=false;get('submission-code').listeners.get('change')();}
    if(action==='next')test.clearSubmission();
    if(action==='pagehide')windowEvents.get('pagehide')();
    assert.equal(request.options.signal.aborted,true,action+' aborts waiting for the old result');
    respond(request,{status:'passed',exit_code:0,stdout:'Late old student result',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(test.state.autograde.result,null);assert.equal(get('autograde-result').hidden,true);assert.equal(get('autograde-stdout').textContent,'');
    if(action==='pagehide')assert.equal(get('autograde-tests').value,'','History navigation must not restore tests or output');
  }
  for(const variant of ['unavailable','missing-image','bad-filename','bad-timeout','empty-tests','malformed-response','truncated-timeout']) {
    const {test,get,pending,requests}=setup();test.bindEvents();
    test.state.autograde.available=variant!=='unavailable';test.state.autograde.runtimes=[{id:'python',label:'Python',installed:variant!=='missing-image'}];
    get('autograde-runtime').value='python';get('autograde-filename').value=variant==='bad-filename'?'../secret.py':'main.py';get('autograde-timeout').value=variant==='bad-timeout'?'31':'1';get('autograde-tests').value=variant==='empty-tests'?'':'assert True';get('submission-text').value='print(1)';get('submission-code').checked=true;
    const running=test.runAutograde();
    if(!['malformed-response','truncated-timeout'].includes(variant)){await running;assert.equal(requests.length,0,variant+' is rejected before sending source');assert.ok(get('autograde-status').textContent);continue;}
    respond(pending(),{status:'timeout',exit_code:null,stdout:'bounded output',stderr:'',timed_out:true,truncated:true,advisory_only:variant==='truncated-timeout'});await running;
    if(variant==='malformed-response'){assert.equal(test.state.autograde.result,null);assert.match(get('autograde-status').textContent,/invalid test result/);}
    else{assert.match(get('autograde-result-title').textContent,/time limit/);assert.match(get('autograde-result-detail').textContent,/truncated/);assert.match(get('autograde-result-detail').textContent,/scores are unchanged/);}
  }
  {
    const {test,get,pending,windowEvents}=setup();test.bindEvents();
    const checking=test.refreshAutogradeRuntimes();windowEvents.get('pagehide')();
    assert.equal(pending().options.signal.aborted,true);
    respond(pending(),{available:true,message:'Late ready',runtimes:[]});await checking;
    assert.equal(test.state.autograde.available,false,'A late catalog must not repopulate a closed page');
  }
  // javac requires a lowercase .java extension; reject incompatible names before any test request.
  for (const extension of ['JAVA','Java','java']) {
    const {test,get,pending,requests,result}=setup();
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',label:'Java',installed:true,extensions:['.java']}];
    get('autograde-runtime').value='java';get('autograde-filename').value='Submission.'+extension;get('autograde-timeout').value='15';get('autograde-tests').value='class Tests {}';get('submission-text').value='class Submission {}';get('submission-code').checked=true;
    test.state.result=result;test.state.overrides={c:{points:7,note:'Keep this score'}};
    const before=JSON.stringify({result:test.state.result,overrides:test.state.overrides,source:get('submission-text').value});
    const running=test.runAutograde();
    if (extension!=='java') {
      await running;assert.equal(requests.length,0);assert.match(get('autograde-status').textContent,/lowercase \.java extension/);
    } else {
      assert.equal(pending().url,'/api/autograde/run');assert.equal(JSON.parse(pending().options.body).source_filename,'Submission.java');
      respond(pending(),{status:'passed',exit_code:0,stdout:'passed',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    }
    assert.equal(JSON.stringify({result:test.state.result,overrides:test.state.overrides,source:get('submission-text').value}),before);
  }
  for (const extension of ['JAVA','Java','java']) {
    const {test,get,pending,requests,result}=setup();test.selectSubmissionMode('project');
    const files=[{path:'src/Submission.java',text:'class Submission {}'},{path:'src/Helper.'+extension,text:'class Helper {}'}];
    test.state.project.files=files;get('submission-text').value='Unmodified canonical source';
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',label:'Java',installed:true,extensions:['.java']}];
    get('autograde-runtime').value='java';get('autograde-entrypoint').value=files[1].path;get('autograde-timeout').value='15';get('autograde-tests').value='class Tests {}';
    test.renderProjectEntrypoints();
    assert.deepEqual(get('autograde-entrypoint').children.map(o=>o.value),extension==='java'?files.map(f=>f.path):['src/Submission.java']);
    if (extension!=='java') assert.equal(get('autograde-entrypoint').value,'src/Submission.java','An incompatible prior selection is removed');
    test.state.result=result;test.state.overrides={c:{points:7,note:'Keep this score'}};
    const before=JSON.stringify({result:test.state.result,overrides:test.state.overrides,files:test.state.project.files,source:get('submission-text').value});
    const running=test.runAutograde();
    if (extension!=='java') {
      await running;assert.equal(requests.length,0,'An incompatible helper is rejected even with a valid entrypoint');assert.match(get('autograde-status').textContent,/lowercase \.java extension/);
    } else {
      assert.equal(pending().url,'/api/autograde/run');assert.deepEqual(JSON.parse(pending().options.body).project_files,files);
      respond(pending(),{status:'passed',exit_code:0,stdout:'passed',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    }
    assert.equal(JSON.stringify({result:test.state.result,overrides:test.state.overrides,files:test.state.project.files,source:get('submission-text').value}),before);
  }
  // Java compile selection affects tests only, never model review or lint evidence.
  {
    const {test,get,pending,result}=setup();test.bindEvents();test.selectSubmissionMode('project');
    const files=[{path:'Main.java',text:'public class Main {}\r\n'},{path:'README.md',text:'resource'},{path:'Tests.java',text:'public class Tests {}\r\n'}];
    test.state.project.files=files;get('submission-text').value=JSON.stringify(files);
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',label:'Java',installed:true,extensions:['.java'],lint_installed:true,lint_label:'Java compiler warnings'}];
    get('autograde-runtime').value='java';get('autograde-entrypoint').value='Main.java';get('autograde-timeout').value='15';get('autograde-tests').value='public class Tests { public static void main(String[] args) {} }';
    test.renderProjectEntrypoints();assert.equal(get('java-compile-sources').hidden,false);
    const choices=get('java-compile-list').querySelectorAll('input');assert.equal(choices.length,2);
    assert.ok(choices.every(input=>input.checked));assert.equal(choices[0].disabled,true);assert.equal(choices[1].disabled,false);
    test.state.result=result;test.state.overrides={c:{points:7,note:'Keep score'}};
    const before=JSON.stringify({result:test.state.result,overrides:test.state.overrides});
    const stale=test.runAutograde(),old=pending();assert.deepEqual(JSON.parse(old.options.body).project_files,files);
    choices[1].checked=false;choices[1].listeners.get('change')();assert.equal(old.options.signal.aborted,true);
    respond(old,{status:'passed',exit_code:0,stdout:'Stale tests',stderr:'',timed_out:false,truncated:false,advisory_only:true});await stale;
    assert.equal(test.state.autograde.result,null);assert.equal(get('autograde-result').hidden,true);
    const testing=test.runAutograde(),testPayload=JSON.parse(pending().options.body);
    assert.deepEqual(testPayload.project_files,files.slice(0,2));assert.equal(testPayload.source_code,files[0].text);
    respond(pending(),{status:'passed',exit_code:0,stdout:'Passed',stderr:'',timed_out:false,truncated:false,advisory_only:true});await testing;
    const linting=test.runLint();assert.deepEqual(JSON.parse(pending().options.body).project_files,files);
    respond(pending(),{status:'passed',exit_code:0,stdout:'Checked all',stderr:'',timed_out:false,truncated:false,advisory_only:true});await linting;
    assert.equal(JSON.stringify({result:test.state.result,overrides:test.state.overrides}),before);
    const grading=test.grade(),gradePayload=JSON.parse(pending().options.body);assert.deepEqual(gradePayload.project_files,files);assert.deepEqual(JSON.parse(gradePayload.text),files);
    respond(pending(),{results:gradePayload.models.map(model=>({label:model.model,ok:true,result})),comparison:[]});await grading;
    get('autograde-entrypoint').value='Tests.java';get('autograde-entrypoint').listeners.get('change')();
    const required=get('java-compile-list').querySelectorAll('input').find(input=>input.value==='Tests.java');assert.equal(required.checked,true);assert.equal(required.disabled,true);
    test.clearSubmission();assert.equal(test.state.project.excludedJava.size,0);assert.equal(get('java-compile-sources').hidden,true);
  }
  // Document review and Code project have distinct import and execution paths.
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();
    const files=[{path:'src/main.py',text:'def add(a, b):\r\n    return a + b\r\n# 世界 \"quoted\"\r\n'},{path:'src/__init__.py',text:''},{path:'README.md',text:'<script>literal project text</script>'}];
    const canonical=JSON.stringify(files);
    get('submission-text').value='Old document';get('mode-project').listeners.get('click')();
    assert.equal(test.state.submissionMode,'project');assert.equal(get('document-input').hidden,true);assert.equal(get('project-input').hidden,false);assert.equal(get('submission-text').value,'');assert.equal(get('submission-code').checked,true);assert.equal(requests.length,0);
    const uploading=test.extractProject({name:'project.tar.gz',size:100});
    assert.equal(pending().url,'/api/code-project/extract');assert.equal(pending().options.body.get('file').name,'project.tar.gz');
    assert.equal(get('grade-button').disabled,true);
    respond(pending(),{files,source_text:canonical,warnings:['<img> is plain text'],file_count:3});await uploading;
    assert.equal(requests.length,1,'Archive import does not start Docker, models, or install dependencies');
    assert.deepEqual(JSON.parse(JSON.stringify(test.state.project.files)),files);assert.equal(get('submission-text').value,canonical);assert.equal(get('submission-text').readOnly,true);assert.equal(get('project-browser').hidden,false);
    assert.equal(get('project-preview-text').textContent,files[0].text);get('project-tree').children[2].click();assert.equal(get('project-preview-text').textContent,files[2].text);assert.equal(get('project-preview-text').querySelectorAll('script').length,0);
    assert.match(get('project-warnings').textContent,/<img>/);assert.equal(get('autograde-filename').hidden,true);
    const checking=test.refreshAutogradeRuntimes();
    const runtime={id:'python',label:'Python',image:'python:3.12-slim',source_filename:'submission.py',extensions:['.py'],test_template:'single template',project_test_template:'project template',installed:true};
    respond(pending(),{available:true,message:'Local Docker ready',runtimes:[runtime]});await checking;
    assert.deepEqual(get('autograde-entrypoint').children.map(o=>o.value),['src/main.py','src/__init__.py']);assert.equal(get('autograde-entrypoint').value,'src/main.py');
    get('autograde-template').click();assert.equal(get('autograde-tests').value,'project template');get('autograde-timeout').value='15';
    test.state.result=result;test.state.comparison={results:[{ok:true,label:'A',result}],comparison:[]};test.state.overrides={c:{points:7,note:'Keep this score'}};
    const before=JSON.stringify({result:test.state.result,comparison:test.state.comparison,overrides:test.state.overrides});
    const running=test.runAutograde();const payload=JSON.parse(pending().options.body);
    assert.deepEqual(payload.project_files,files);assert.equal(payload.source_filename,'src/main.py');assert.equal(payload.source_code,files[0].text);
    respond(pending(),{status:'passed',exit_code:0,stdout:'passed',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(JSON.stringify({result:test.state.result,comparison:test.state.comparison,overrides:test.state.overrides}),before,'Project tests preserve prior grading decisions');
    const grading=test.grade(),gradePayload=JSON.parse(pending().options.body);assert.equal(pending().url,'/api/compare');assert.equal(gradePayload.text,canonical);assert.equal(gradePayload.submission_type,'code');assert.deepEqual(gradePayload.project_files,files);
    respond(pending(),{results:gradePayload.models.map(model=>({label:model.model,ok:true,result})),comparison:[]});await grading;
    assert.ok(!('project_files' in test.workspaceSnapshot()),'Project source never enters saved model configuration');
    get('mode-document').click();assert.equal(test.state.project.files.length,0);assert.equal(get('project-browser').hidden,true);assert.equal(get('project-preview-text').textContent,'');assert.equal(get('submission-text').value,'');assert.equal(get('submission-code').checked,false);assert.equal(get('document-input').hidden,false);assert.equal(test.state.result,null);
    assert.equal(get('autograde-tests').value,'project template','Instructor tests stay on the page until reset or navigation');
    const count=requests.length;await test.extractProject({name:'wrong-workflow.zip',size:100});assert.equal(requests.length,count);
  }
  for(const action of ['mode','next','pagehide','replace']) {
    const {test,get,pending,requests,windowEvents}=setup();test.bindEvents();test.selectSubmissionMode('project');
    const uploading=test.extractProject({name:'old.zip',size:100}),old=pending();let newer;
    if(action==='mode')test.selectSubmissionMode('document');
    if(action==='next')test.clearSubmission();
    if(action==='pagehide')windowEvents.get('pagehide')();
    if(action==='replace')newer=test.extractProject({name:'new.zip',size:100});
    assert.equal(old.options.signal.aborted,true,action+' cancels old archive response');
    respond(old,{files:[{path:'old.py',text:'old source'}],source_text:JSON.stringify([{path:'old.py',text:'old source'}]),warnings:[]});await uploading;
    assert.equal(test.state.project.files.length,0);assert.equal(get('submission-text').value,'');assert.equal(get('project-preview-text').textContent,'');
    if(action==='replace'){assert.equal(test.state.project.loading,true,'Old completion cannot reset a new import');respond(pending(),{files:[{path:'new.py',text:'new source'}],source_text:JSON.stringify([{path:'new.py',text:'new source'}]),warnings:[]});await newer;assert.equal(test.state.project.filename,'new.zip');assert.equal(requests.length,2);}
  }
  {
    const {test,get,pending,requests}=setup();test.bindEvents();test.selectSubmissionMode('project');
    for(const file of [{name:'app.exe',size:2},{name:'oversized.zip',size:16*1024*1024}])await test.extractProject(file);
    assert.equal(requests.length,0);
    get('project-file').files=[{name:'a.zip',size:2},{name:'b.zip',size:2}];get('project-file').listeners.get('change')();assert.equal(requests.length,0);assert.match(get('project-status').textContent,/one project/);
    const uploading=test.extractProject({name:'bad.zip',size:2});respond(pending(),{files:[{path:'app.py',text:'x'}],warnings:[]});await uploading;
    assert.equal(test.state.project.files.length,0);assert.match(get('project-status').textContent,/invalid code project/);
    await test.grade();assert.equal(requests.length,1,'An empty project cannot be sent to grading');
  }
  // Local lint is explicit, independent of instructor tests, and advisory only.
  {
    const {test,get,requests,pending,result}=setup(); test.bindEvents();
    test.state.autograde.available=true;
    test.state.autograde.runtimes=[{id:'python',label:'Python',installed:true,lint_installed:true,lint_label:'Ruff'}];
    get('autograde-runtime').value='python';get('autograde-filename').value='source.py';get('autograde-timeout').value='15';
    get('submission-text').value='import os\n';get('submission-code').checked=true;get('autograde-tests').value='';
    test.state.result=result;test.state.overrides={c:{points:7,note:'Keep'}};
    test.state.autograde.result={status:'passed'};get('autograde-result').hidden=false;
    const before=JSON.stringify({result:test.state.result,overrides:test.state.overrides,revision:test.state.revision});
    test.renderAutogradeControls();assert.equal(get('lint-run').disabled,false);assert.equal(get('autograde-run').disabled,true);
    const running=get('lint-run').click();assert.equal(pending().url,'/api/autograde/lint');
    const payload=JSON.parse(pending().options.body);assert.equal(payload.source_code,'import os\n');assert.ok(!('test_code' in payload));
    assert.equal(get('autograde-run').disabled,true);assert.equal(get('lint-run').disabled,true);
    await test.runLint();await test.runAutograde();assert.equal(requests.length,1,'No concurrent tests or duplicate lint');
    respond(pending(),{status:'failed',exit_code:1,stdout:'source.py:1:8: F401 unused import\n<img onerror=alert(1)>',stderr:'',timed_out:false,truncated:false,advisory_only:true,diagnostic_label:'Ruff'});await running;
    assert.equal(get('lint-result-title').textContent,'Code issues reported');assert.equal(get('lint-stdout').children.length,0);
    assert.match(get('lint-stdout').textContent,/F401/);assert.match(get('lint-result-detail').textContent,/scores are unchanged/);
    assert.equal(test.state.autograde.result.status,'passed');assert.equal(get('autograde-result').hidden,false,'Lint does not erase test evidence');
    assert.equal(JSON.stringify({result:test.state.result,overrides:test.state.overrides,revision:test.state.revision}),before);
    get('autograde-tests').value='assert True';const tests=test.runAutograde();
    respond(pending(),{status:'passed',exit_code:0,stdout:'ok',stderr:'',timed_out:false,truncated:false,advisory_only:true});await tests;
    assert.equal(get('lint-result').hidden,false,'Running instructor tests does not erase lint evidence');
    assert.ok(!('lint' in test.exportResult()),'Diagnostics do not silently alter grade exports');
  }
  for(const action of ['source','next','pagehide','mode']) {
    const {test,get,pending,windowEvents}=setup();test.bindEvents();
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'node',label:'Node',installed:true,lint_installed:true,lint_label:'ESLint'}];
    get('autograde-runtime').value='node';get('autograde-filename').value='source.js';get('autograde-timeout').value='15';get('submission-text').value='const unused = 1;';get('submission-code').checked=true;
    const running=test.runLint(),request=pending();
    if(action==='source')get('submission-text').listeners.get('input')();
    if(action==='next')test.clearSubmission();
    if(action==='pagehide')windowEvents.get('pagehide')();
    if(action==='mode')test.selectSubmissionMode('project');
    assert.equal(request.options.signal.aborted,true,action+' cancels pending lint');
    respond(request,{status:'passed',exit_code:0,stdout:'Old source data',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(test.state.lint.result,null);assert.equal(get('lint-result').hidden,true);assert.equal(get('lint-stdout').textContent,'');
  }
  {
    const {test,get,requests,pending}=setup();test.bindEvents();
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'python',label:'Python',installed:true,lint_installed:false,lint_label:'Ruff'}];
    get('autograde-runtime').value='python';get('submission-text').value='x=1';get('submission-code').checked=true;
    test.renderAutogradeControls();assert.equal(get('lint-run').disabled,true);assert.match(get('lint-setup').textContent,/permission/);
    await test.runLint();assert.equal(requests.length,0,'Missing linters never download or send source');
    test.state.autograde.runtimes[0].lint_installed=true;test.selectSubmissionMode('project');
    const files=[{path:'src/a.py',text:'x=1'},{path:'src/b.py',text:'y=2'}];test.state.project.files=files;
    get('submission-text').value='canonical';get('autograde-entrypoint').value='src/a.py';get('autograde-timeout').value='15';
    const running=test.runLint();assert.deepEqual(JSON.parse(pending().options.body).project_files,files);
    respond(pending(),{status:'passed',exit_code:0,stdout:'',stderr:'',timed_out:false,truncated:false,advisory_only:false});await running;
    assert.equal(test.state.lint.result,null);assert.match(get('lint-status').textContent,/invalid code-check/);
  }
  // Local findings resolve exact source paths, preserve evidence, and never affect grades.
  for (const example of [
    {path:'src/a.py',runtime:'python',output:'project/src/a.py:2:3: F401 unused import',label:'Python'},
    {path:'src/a.js',runtime:'node',output:'/work/project/src/a.js\n  2:3  warning  unused value  no-unused-vars',label:'JavaScript'},
    {path:'src/A.java',runtime:'java',output:'/work/project/src/A.java:2: warning: unchecked conversion',label:'Java'},
    {path:'src/a.cpp',runtime:'cpp',output:'/work/project/src/a.cpp:2:3: warning: unused variable',label:'C++'},
  ]) {
    const {test,get,pending,requests,result}=setup();test.bindEvents();test.selectSubmissionMode('project');
    const source='first\r\nsecond <img src=x onerror=alert(1)>\r\nthird';
    test.state.project.files=[{path:example.path,text:source},{path:'other/a.py',text:'different file'},{path:'project/'+example.path,text:'collision first\ncollision second'}];
    get('submission-text').value=JSON.stringify(test.state.project.files);get('autograde-entrypoint').value=example.path;get('autograde-timeout').value='15';get('autograde-runtime').value=example.runtime;
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:example.runtime,label:example.label,installed:true,lint_installed:true}];
    test.state.result=result;test.state.overrides={c:{points:7,note:'Do not change'}};
    const before=JSON.stringify(test.exportResult());
    const running=test.runLint();
    // Unknown paths, traversal, URLs, ambiguous basenames and invalid lines remain raw text only.
    const invalid='\n/work/project/../src/a.py:2:1: traversal\nhttps://example.com/a.py:2:1: url\na.py:1:1: ambiguous\n'+example.path+':9999:1: outside source\n'+example.path+':0:1: zero line';
    const output=example.output+invalid;
    respond(pending(),{status:'failed',exit_code:1,stdout:output,stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    const buttons=get('lint-findings').children;assert.equal(buttons.length,1);assert.equal(buttons[0].tagName,'button');assert.equal(buttons[0].type,'button');
    buttons[0].click();assert.equal(requests.length,1,'Navigation makes no request');assert.equal(get('project-preview-name').textContent,example.path);
    assert.equal(get('project-preview-text').textContent,source);assert.equal(get('project-preview-text').querySelectorAll('img').length,0);
    assert.ok(get('project-preview-language').textContent.startsWith(example.label));
    const highlighted=get('project-preview-text').querySelectorAll('.code-target-line');assert.equal(highlighted.length,1);assert.equal(highlighted[0].getAttribute('data-line'),'2');
    assert.match(get('project-preview-issue').textContent,/unused|unchecked/);assert.equal(get('lint-stdout').textContent,output);
    assert.equal(JSON.stringify(test.exportResult()),before,'Viewing issues cannot alter grade exports');
    test.clearSubmission();buttons[0].click();assert.equal(get('project-preview-text').textContent,'','Old links cannot reopen previous student source');assert.equal(get('lint-findings').children.length,0);
  }
  {
    const {test,get,pending,requests,result}=setup();test.bindEvents();
    const source='import os\r\n'+'# filler\r\n'.repeat(12000)+'bad = "<script>literal</script>"\r\n';
    get('submission-text').value=source;get('submission-code').checked=true;get('autograde-runtime').value='python';get('autograde-filename').value='main.py';get('autograde-timeout').value='15';
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'python',label:'Python',installed:true,lint_installed:true}];test.state.result=result;
    const before=JSON.stringify(test.exportResult()),running=test.runLint();
    respond(pending(),{status:'failed',exit_code:1,stdout:'/work/main.py:12002:1: F841 unused value <img>',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    const link=get('lint-findings').children[0];assert.ok(link);link.click();
    assert.equal(get('lint-source').hidden,false);assert.equal(get('lint-source-name').textContent,'main.py');
    assert.equal(get('lint-source-text').textContent,source);assert.equal(get('lint-source-text').children.length,3,'Large source keeps bounded DOM nodes');
    assert.equal(get('lint-source-text').querySelectorAll('.code-target-line')[0].getAttribute('data-line'),'12002');assert.equal(get('lint-source-text').querySelectorAll('script').length,0);
    assert.equal(JSON.stringify(test.exportResult()),before);assert.equal(requests.length,1);
    get('submission-text').value='new source';get('submission-text').listeners.get('input')();link.click();
    assert.equal(get('lint-source').hidden,true);assert.equal(get('lint-source-text').textContent,'');assert.equal(get('lint-findings').children.length,0);
  }
  // JavaScript line separators count for ESLint and its viewer, not for Python.
  for (const path of ['a.js','a.py']) {
    const {test,get,pending}=setup();test.bindEvents();const source='one\u2028two\u2029three';
    get('submission-text').value=source;get('submission-code').checked=true;get('autograde-runtime').value=path.endsWith('.js')?'node':'python';get('autograde-filename').value=path;get('autograde-timeout').value='15';
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:get('autograde-runtime').value,lint_installed:true}];
    const running=test.runLint();respond(pending(),{status:'failed',exit_code:1,stdout:path+':3:1: issue',stderr:'',timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(get('lint-findings').children.length,path.endsWith('.js')?1:0);
    if(path.endsWith('.js')){get('lint-findings').children[0].click();assert.equal(get('lint-source-text').textContent,source);assert.equal(get('lint-source-text').querySelectorAll('.code-target-line')[0].textContent,'three');}
  }
  {
    const {test,get,pending}=setup();test.bindEvents();test.selectSubmissionMode('project');
    test.state.project.files=[{path:'Main.java',text:'class Main {}'},{path:'Other.java',text:'class Other {}'}];get('submission-text').value=JSON.stringify(test.state.project.files);get('autograde-entrypoint').value='Main.java';get('autograde-runtime').value='java';get('autograde-timeout').value='15';
    test.state.autograde.available=true;test.state.autograde.runtimes=[{id:'java',lint_installed:true}];
    const running=test.runLint();const output='/work/project/Main.java:1: error: real issue\n/work/project/Other.java:1: error: echoed source\n^\nOther.java:1: error: bogus\n'+'x:1'.repeat(20000)+'\u2028';
    respond(pending(),{status:'failed',exit_code:1,stdout:'',stderr:output,timed_out:false,truncated:false,advisory_only:true});await running;
    assert.equal(get('lint-findings').children.length,1);assert.match(get('lint-findings').children[0].textContent,/Main.java:1/);assert.equal(get('lint-stderr').textContent,output);
  }
  // Highlighting decorates inert text only; source evidence is preserved byte-for-byte.
  {
    const {test,get}=setup();const source='def hello():\r\n    return "<img src=x onerror=alert(1)>" # note\n';
    test.renderCodePreview('src/example.py',source);
    assert.equal(get('project-preview-text').textContent,source);
    assert.match(get('project-preview-language').textContent,/Python/);
    assert.ok(get('project-preview-text').querySelectorAll('.code-keyword').length);
    assert.ok(get('project-preview-text').querySelectorAll('.code-string').length);
    assert.ok(get('project-preview-text').querySelectorAll('.code-comment').length);
    assert.equal(get('project-preview-text').querySelectorAll('img').length,0);
    assert.deepEqual(get('project-preview-text').children.map(line=>line.attributes['data-line']),['1','2','3']);
    test.renderCodePreview('data.json','{"key": 42, "html": "<script>bad()</script>"}');
    assert.match(get('project-preview-language').textContent,/JSON/);assert.equal(get('project-preview-text').querySelectorAll('script').length,0);
    assert.ok(get('project-preview-text').querySelectorAll('.code-number').length);
    const large='x'.repeat(100001);test.renderCodePreview('large.py',large);
    assert.equal(get('project-preview-text').textContent,large);assert.equal(get('project-preview-text').children.length,0);
    assert.match(get('project-preview-language').textContent,/large file/);
    const manyLines='x\r'.repeat(3001);test.renderCodePreview('many.py',manyLines);
    assert.equal(get('project-preview-text').textContent,manyLines);assert.equal(get('project-preview-text').children.length,0,'CR-only files also honor the DOM line limit');
    test.clearSubmission();assert.equal(get('project-preview-text').textContent,'');assert.equal(get('project-preview-language').textContent,'');
  }
  console.log('PASS: separate document/project workflows, archive previews and canonical project grading; explicit local Docker tests, unchanged grades, inert output, and stale-result cancellation; native PDF text and SQL preserved verbatim; separate embedded image selection and local crop drafts; partial-view failures explicit; persisted detail settings, stale-request cancellation, safe rendering and unchanged scores during recognition; existing upload/rubric/model/grading/explanation/privacy checks.');
})().catch(error=>{console.error(error);process.exitCode=1;});
