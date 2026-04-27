# AuditX – Financial Risk Analysis System

##  Overview
AuditX is a machine learning-based system designed to analyze and predict risk associated with vendors involved in government fund allocation. The system helps identify high-risk entities using data-driven insights and enables better monitoring and decision-making.

##  Features
- Vendor risk prediction using machine learning
- Risk scoring based on multiple parameters
- Complaint management system for reporting issues
- Admin dashboard for monitoring and analysis
- Data-driven insights for fraud detection

## Tech Stack
Frontend: React.js  
Backend: Node.js, Express.js  
Machine Learning: Python, XGBoost  
Database: MongoDB  
Tools: REST APIs, Git  

## Project Structure
auditx/
│── frontend/
│── backend/
│── ml-model/
│── package.json
│── .gitignore

##  Setup Instructions
python api_server.py
and then 
python generator.py

##  Environment Variables
Create a .env file in backend:

MONGO_URI=your_mongodb_connection  
PORT=5000  

##  Screenshots
<img width="1904" height="913" alt="Screenshot 2026-04-27 212709" src="https://github.com/user-attachments/assets/219273a0-68c5-4dbc-b9ac-0dbcdd1f8565" />
<img width="1856" height="868" alt="Screenshot 2026-04-27 212803" src="https://github.com/user-attachments/assets/561335ab-a0ea-48e1-8e03-0699bd09b3b3" />
<img width="1878" height="621" alt="Screenshot 2026-04-27 212843" src="https://github.com/user-attachments/assets/eb6653b4-4b97-4385-b558-cc86af92c828" />


##  Future Improvements
- Improve model accuracy with real datasets  
- Add real-time analytics dashboard  
- Deploy full system on cloud  

##  Author
Rutuja Jabras
