// The frames ROOT 6.40.04 draws things in, written to frames.txt: root -b -q -l frames.C
void say(const char*w, TCanvas*c){ c->Update(); printf("%s %.12g %.12g %.12g %.12g\n",w,c->GetUxmin(),c->GetUxmax(),c->GetUymin(),c->GetUymax()); }
void frames(){
  double X[4][5]={{1,2,3,4,5},{0.1,2,30,400,5000},{-3,-2,-1,4,9},{-9,-5,-4,-3,-2}};
  double Y[4][5]={{10,12,11,14,13},{0.5,60,3,2,900},{-1,3,0.2,5,2},{-9,-5,-4,-3,-2}};
  double E[5]={0.5,0.5,0.5,1,3};
  for(int l=0;l<4;l++) for(int i=0;i<4;i++){
    if (l&&i==3) continue;
    auto c=new TCanvas(Form("c%d%d",l,i)); c->SetLogx(l&1); c->SetLogy(l>>1);
    auto g=new TGraph(5,X[i],Y[i]); g->Draw("alp"); say(Form("graph %d %d",l,i),c);
    c=new TCanvas(Form("e%d%d",l,i)); c->SetLogx(l&1); c->SetLogy(l>>1);
    auto ge=new TGraphErrors(5,X[i],Y[i],E,E); ge->Draw("ap"); say(Form("errors %d %d",l,i),c);
    c=new TCanvas(Form("m%d%d",l,i)); c->SetLogx(l&1); c->SetLogy(l>>1);
    auto m=new TMultiGraph; m->Add(new TGraph(5,X[i],Y[i])); m->Add(new TGraphErrors(5,X[0],Y[0],E,E)); m->Draw("ap"); say(Form("multi %d %d",l,i),c);
  }
  double H[6][5]={{10,12,11,14,13},{1,60,3,2,900},{-1,3,0,5,2},{-9,-5,-4,-3,-2},{7,7,7,7,7},{0,0,0,0,0}};
  for(int l=0;l<2;l++) for(int i=0;i<6;i++){ if (l&&(i==3)) continue; for (int o=0;o<2;o++){
    auto c=new TCanvas(Form("h%d%d%d",l,i,o)); c->SetLogy(l); gStyle->SetOptStat(0);
    auto h=new TH1D(Form("hh%d%d%d",l,i,o),"",5,0,5); for(int b=0;b<5;b++) h->SetBinContent(b+1,H[i][b]); h->Draw(o?"e":"hist"); say(Form("hist%d %d %d",o,l,i),c); }}
  auto c=new TCanvas("z"); auto g=new TGraph(5,X[0],Y[0]); g->SetMinimum(-1); g->Draw("ap"); say("graph 8 0",c);
  c=new TCanvas("z2"); auto f=new TF1("f","x*x+3",1,4); f->Draw(); say("func 0 0",c);
  c=new TCanvas("z3"); auto f2=new TF1("f2","sin(x)",0,7); f2->Draw(); say("func 0 1",c);
  c=new TCanvas("z4"); c->SetLogy(); auto f3=new TF1("f3","exp(x)",0,7); f3->Draw(); say("func 2 2",c);
  c=new TCanvas("z5"); auto s=new THStack("s",""); for(int i=0;i<2;i++){auto h=new TH1D(Form("s%d",i),"",5,0,5); for(int b=0;b<5;b++) h->SetBinContent(b+1,H[0][b]); s->Add(h);} s->Draw(); say("stack 0 0",c);
  c=new TCanvas("z6"); s->Draw("nostack"); say("stack 0 1",c);
  c=new TCanvas("z7"); c->SetLogy(); s->Draw(); say("stack 2 0",c);
}
