// Text written into pictures by ROOT's TASImage from matplotlib's own DejaVuSans.ttf.
void written()
{
   auto big = [] { auto p = new TASImage(150, 60); p->FillRectangle("#ffeeddcc", 0, 0, 150, 60);
                   p->FillRectangle("#ff203040", 60, 0, 90, 30); return p; };
   auto a = big(); a->DrawText(4, 3, "Wavy AVg!", 24, "#0000ff", "./DejaVuSans.ttf"); a->WriteImage("written_0.png");
   auto b = big(); b->DrawText(-5, 40, "Tilting j", 32, "#80ff0000", "./DejaVuSans.ttf"); b->WriteImage("written_1.png");
   new TCanvas("c", "c", 104, 78);
   auto e = big(); e->DrawText(30, 20, "clipped here", 20, "#00ff00", "./DejaVuSans.ttf"); e->WriteImage("written_3.png");
}
