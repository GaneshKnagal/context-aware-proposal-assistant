import os
from fpdf import FPDF

def create_sample_pdf():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Title Header
    pdf.set_font("Helvetica", style="B", size=20)
    pdf.cell(0, 10, "Shining Cloud - Corporate Profile", align="C")
    pdf.ln(15)
    
    # Section 1
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 8, "1. Company Overview")
    pdf.ln(8)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 5, "Shining Cloud is a premier creative agency and technology provider specializing in 3D Architectural Visualization, Physical Scale Models, and interactive virtual reality walkthroughs. Founded with a vision to merge physical craftsmanship and digital innovation, we assist real estate developers, urban planners, and architects in presenting their visions to investors and clients.")
    pdf.ln(5)
    
    # Section 2
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 8, "2. Our Services")
    pdf.ln(8)
    
    services = [
        ("3D Interactive Walkthroughs", "High-fidelity browser-based and VR environments that allow users to walk through buildings and spaces virtually before they are built. Uses advanced rendering and physics."),
        ("Architectural Scale Models", "Precision physical models hand-crafted using state-of-the-art 3D printing, laser cutting, and traditional artisan modeling. Ideal for exhibition centers and sales galleries."),
        ("Digital Twin Simulations", "AI/ML powered smart simulations that represent structural spaces in real-time, helping property managers optimize energy use and navigate structural flows."),
        ("Interactive Brand Visuals", "Polished renderings, cinematic architectural flythrough videos, and marketing collateral designed to maximize presales.")
    ]
    for title, desc in services:
        pdf.set_font("Helvetica", style="B", size=11)
        pdf.cell(0, 6, f"- {title}:")
        pdf.ln(6)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 5, desc)
        pdf.ln(2)
        
    pdf.ln(3)
    
    # Section 3
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 8, "3. Industries We Work With")
    pdf.ln(8)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 5, "We work closely with Tier-1 Real Estate Developers, Architectural Firms, Civil Engineering Consultants, Municipal Urban Planning Boards, and Heritage Restoration Committees.")
    pdf.ln(5)
    
    # Section 4
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 8, "4. Corporate Standards and Policies")
    pdf.ln(8)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 5, "Quality Assurance: Every physical model undergoes a double inspection. Digital renders are subject to three review rounds.\n\nPayment Terms: We operate on a standard milestone basis: 50% advance, 30% on midway review, and 20% on delivery and hand-over.\n\nTurnaround Times: Walkthroughs take 4-6 weeks; physical models take 6-8 weeks depending on complexity.")
    
    pdf.output("shining_cloud_profile.pdf")
    print("Sample PDF 'shining_cloud_profile.pdf' generated successfully!")

if __name__ == "__main__":
    create_sample_pdf()
