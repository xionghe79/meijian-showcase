import {test,expect} from '@playwright/test';

test('report-bound general factors and improvement render with source',async({page})=>{
  const observation={observation_id:'syn-o1',region_code:'FOREHEAD',subregion:'forehead_transverse_skin_line',side:'unknown',feature:'crease',appearance:'visible',reference:null,evidence:[{photo_id:'P01',view:'front',subregion:'forehead_transverse_skin_line'}],uncertainty_codes:['candidate_only'],text:'合成候选观察'};
  const binding={...observation,request_id:'syn-r1',limitations:['assessment_incomplete']};
  const explanation={...binding,status:'matched',release_version:'synthetic-doc-v1',notice:'合成测试',knowledge:['position','term'].map(role=>({knowledge_id:role,revision:1,role,text:'合成知识',citations:[{source_id:'DOC33-LOCAL',locator:'合成表第2行'}]})),plain_language:{explanation_id:'syn-e1',revision:1,meaning:'合成含义',scope:'不能确定个人病因',general_limitations:['合成局限'],binding},general_guidance:{factors:'合成一般因素说明',improvement:'合成基础改善方向',personal_cause_confirmed:false,source_title:'synthetic-source',source_sha256:'a'.repeat(64),review_status:'ai_editorial_checked',boundary:'不是个人医疗方案'}};
  await page.route('**/api/v1/live/**',route=>{
    const path=new URL(route.request().url()).pathname;
    let json:unknown={};
    if(path.endsWith('/sessions'))json={id:'synthetic',token:'synthetic'};
    if(path.endsWith('/prepare'))json={revision:1,challenge:'synthetic',model:'synthetic',endpoint:'https://example.invalid'};
    if(path.endsWith('/status'))json={status:'succeeded'};
    if(path.endsWith('/report'))json={source:'synthetic',diagnostic:null,failure_phase:null,provenance:{},report:{request_id:'syn-r1',overview:'合成报告',notice:'合成测试',status:'partial',error_code:null,remote_api_called:false,full_text:'合成报告',regions:[{code:'FOREHEAD',title:'额部',assessment:'partial',text:'合成范围',limitations:['assessment_incomplete'],observations:[observation]}]}};
    if(path.endsWith('/explanations'))json=explanation;
    return route.fulfill({json});
  });
  await page.goto('/');
  const image=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGklEQVR4nO3BAQ0AAADCoPdP7WYOoAAAALoBDCAAATV8oiUAAAAASUVORK5CYII=','base64');
  for(const id of ['P01','P02'])await page.getByLabel(`选择 ${id} 照片`).setInputFiles({name:'synthetic.png',mimeType:'image/png',buffer:image});
  await page.getByRole('checkbox',{name:/确认已成年/}).check();
  await page.getByRole('button',{name:'准备真实分析'}).click();
  await page.getByRole('checkbox',{name:/我已核对/}).check();
  await page.getByRole('button',{name:'确认本次真实发送'}).click();
  await page.getByRole('button',{name:'查看解释',exact:true}).click();
  await expect(page.getByText('合成一般因素说明',{exact:true})).toBeVisible();
  await expect(page.getByText('合成基础改善方向',{exact:true})).toBeVisible();
  await page.getByText('知识版本与出处',{exact:true}).click();
  await expect(page.getByText('来源：synthetic-source',{exact:true})).toBeVisible();
});
