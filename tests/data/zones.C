void one(const char*n, int lw, int fs, int np, double*x, double*y, int w, int h){ auto c=new TCanvas(n,"",w,h); auto g=new TGraph(np,x,y); g->SetLineWidth(lw); g->SetFillStyle(fs); g->SetLineColor(2); g->SetFillColor(4); g->Draw("AL"); c->SaveAs(TString(n)+".png"); }
void zones(){ double x[]={1,2,3,4,5},y[]={1,3,2,4,3}; 
 one("a",1503,1001,5,x,y,404,328); one("b",-1503,1001,5,x,y,404,328);
 double u[]={1,1,2,2,2,1.5,1},v[]={1,2,2,2,1,0.5,1}; one("e",1002,1001,7,u,v,404,328); one("f",-2002,1001,7,u,v,404,328); one("g",300,1001,5,x,y,404,328); }
