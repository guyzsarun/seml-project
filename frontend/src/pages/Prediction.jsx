import { useState } from 'react';
import axios from 'axios';
import { toast } from 'react-toastify';

const API_URL = 'http://127.0.0.1:8000/api';

function Prediction() {
    // 1. สร้าง State สำหรับเก็บข้อมูลฟอร์ม
    const [formData, setFormData] = useState({
        age: '',
        sex: 'M',
        chestPainType: 'ASY',
        restingBP: '',
        cholesterol: '',
        fastingBS: '0',
        restingECG: 'Normal',
        maxHR: '',
        exerciseAngina: 'N',
        oldpeak: '',
        stSlope: 'Flat'
    });

    
    const [isLoading, setIsLoading] = useState(false);
    const [result, setResult] = useState(null);

    
    const { 
        age, sex, chestPainType, restingBP, 
        cholesterol, fastingBS, restingECG, 
        maxHR, exerciseAngina, oldpeak, stSlope 
    } = formData;

   
    const onChange = (e) => {
        setFormData((prevState) => ({
            ...prevState,
            [e.target.name]: e.target.value
        }));
    
        if (result) setResult(null);
    };

   
    const onClear = () => {
        setFormData({
            age: '',
            sex: 'M',
            chestPainType: 'ASY',
            restingBP: '',
            cholesterol: '',
            fastingBS: '0',
            restingECG: 'Normal',
            maxHR: '',
            exerciseAngina: 'N',
            oldpeak: '',
            stSlope: 'Flat'
        });
        setResult(null); 
        toast.info('Form cleared', { autoClose: 1000 });
    };

    
    const closeModal = () => {
        setResult(null);
    };

    const onSubmit = async (e) => {
        e.preventDefault();

        const userString = localStorage.getItem('user');
        const user = userString ? JSON.parse(userString) : null;


        if (!user || !user.access_token) {
            toast.error('กรุณาเข้าสู่ระบบ (Login) ก่อนทำนายผลครับ!');
            return;
        }
        
        // Basic Validation
        if (!age || age <= 0) {
            toast.error('Please enter a valid Age (greater than 0).');
            document.getElementById('age').focus();
            return;
        }
        if (!restingBP || restingBP <= 0) {
            toast.error('Please enter a valid Resting Blood Pressure.');
            document.getElementById('restingBP').focus();
            return;
        }
        if (!cholesterol || cholesterol <= 0) {
            toast.error('Please enter a valid Serum Cholesterol.');
            document.getElementById('cholesterol').focus();
            return;
        }
        if (!maxHR || maxHR <= 0) {
            toast.error('Please enter a valid Maximum Heart Rate.');
            document.getElementById('maxHR').focus();
            return;
        }

        const predictionData = {
            Age: Number(age),
            Sex: sex,
            ChestPainType: chestPainType,
            RestingBP: Number(restingBP),
            Cholesterol: Number(cholesterol),
            FastingBS: Number(fastingBS),
            RestingECG: restingECG,
            MaxHR: Number(maxHR),
            ExerciseAngina: exerciseAngina,
            Oldpeak: Number(oldpeak),
            ST_Slope: stSlope
        };
        
        try {
            setIsLoading(true);
            setResult(null);
            toast.info('Processing prediction...', { autoClose: 1200 });

          
            const token = user.access_token;
            const response = await axios.post(`${API_URL}/predict?token=${token}`, predictionData);

            setResult(response.data);

            if (response.data.prediction === 'high_risk') {
                toast.warning('High risk detected!');
            } else {
                toast.success('Low risk result.');
            }
        } catch (error) {
       
            if (error.response && error.response.status === 401) {
                toast.error("เซสชันหมดอายุ หรือ Token ไม่ถูกต้อง กรุณา Login ใหม่อีกครั้งครับ");
            } else {
                const message =
                    error.response?.data?.message ||
                    error.response?.data?.detail || 
                    error.message ||
                    'Prediction request failed';
                toast.error(message);
            }
            console.error('Prediction API error:', error);
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <>
            <section className="heading">
                <h1>Heart Disease Prediction</h1>
                <p>Please enter patient details to assess the risk</p>
            </section>

            <section className="form">
                <form onSubmit={onSubmit}>
                    <div className="form-group">
                        <label>Age</label>
                        <input type='number' className='form-control' id='age' name='age' value={age} onChange={onChange} required />
                    </div>

                    <div className="form-group">
                        <label>Sex</label>
                        <select className='form-control' id='sex' name='sex' value={sex} onChange={onChange}>
                            <option value="M">Male</option>
                            <option value="F">Female</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Chest Pain Type</label>
                        <select className='form-control' id='chestPainType' name='chestPainType' value={chestPainType} onChange={onChange}>
                            <option value="ASY">ASY (Asymptomatic)</option>
                            <option value="NAP">NAP (Non-Anginal Pain)</option>
                            <option value="ATA">ATA (Atypical Angina)</option>
                            <option value="TA">TA (Typical Angina)</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Resting Blood Pressure (mm Hg)</label>
                        <input type='number' className='form-control' id='restingBP' name='restingBP' value={restingBP} onChange={onChange} required />
                    </div>

                    <div className="form-group">
                        <label>Serum Cholesterol (mg/dl)</label>
                        <input type='number' className='form-control' id='cholesterol' name='cholesterol' value={cholesterol} onChange={onChange} required />
                    </div>

                    <div className="form-group">
                        <label>Fasting Blood Sugar {'>'} 120 mg/dl</label>
                        <select className='form-control' id='fastingBS' name='fastingBS' value={fastingBS} onChange={onChange}>
                            <option value="0">No (0)</option>
                            <option value="1">Yes (1)</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Resting ECG</label>
                        <select className='form-control' id='restingECG' name='restingECG' value={restingECG} onChange={onChange}>
                            <option value="Normal">Normal</option>
                            <option value="LVH">LVH</option>
                            <option value="ST">ST</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Maximum Heart Rate Achieved</label>
                        <input type='number' className='form-control' id='maxHR' name='maxHR' value={maxHR} onChange={onChange} required />
                    </div>

                    <div className="form-group">
                        <label>Exercise Induced Angina</label>
                        <select className='form-control' id='exerciseAngina' name='exerciseAngina' value={exerciseAngina} onChange={onChange}>
                            <option value="N">No (N)</option>
                            <option value="Y">Yes (Y)</option>
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Oldpeak (ST depression)</label>
                        <input type='number' step="0.1" className='form-control' id='oldpeak' name='oldpeak' value={oldpeak} onChange={onChange} required />
                    </div>
                    <div className="form-group">
                        <label>ST Slope</label>
                        <select
                            className="form-control"
                            id="stSlope"
                            name="stSlope"
                            value={stSlope}
                            onChange={onChange}
                        >
                            <option value="Up">Up</option>
                            <option value="Flat">Flat</option>
                            <option value="Down">Down</option>
                        </select>
                    </div>

                    {/* ปุ่ม Predict */}
                    <div className="form-group">
                        <button type="submit" className='btn btn-block' disabled={isLoading}>
                            {isLoading ? 'Analyzing...' : 'Predict Risk'}
                        </button>
                    </div>

                    {/* ปุ่ม Clear */}
                    <div className="form-group" style={{ marginTop: '10px' }}>
                        <button 
                            type="button" 
                            className='btn btn-block' 
                            style={{ backgroundColor: '#e0e0e0', color: '#333' }}
                            onClick={onClear} 
                            disabled={isLoading}
                        >
                            Clear Data
                        </button>
                    </div>
                </form>
            </section>

             {/* ========== Modal Popup Section ========== */}
             {result && (
                <div style={modalOverlayStyle}>
                    <div style={{
                        ...modalContentStyle, 
                        borderTop: `8px solid ${result.prediction === 'high_risk' ? '#ef5350' : '#66bb6a'}`
                    }}>
                        <h2 style={{ color: result.prediction === 'high_risk' ? '#d32f2f' : '#2e7d32', marginTop: 0 }}>
                            Prediction Result
                        </h2>
                        
                        <p style={{ fontSize: '1.2rem', fontWeight: 'bold' }}>
                            Status: <span style={{color: result.prediction === 'high_risk' ? '#d32f2f' : '#2e7d32'}}>{result.risk_label.toUpperCase()}</span>
                        </p>
                        
                        <div style={{ margin: '20px 0', padding: '15px', backgroundColor: '#f5f5f5', borderRadius: '8px' }}>
                            <p style={{ margin: 0, fontSize: '1rem', color: '#555' }}>
                                Model Raw Output (Class): <span style={{ fontSize: '1.5rem', fontWeight: 'bold', color: '#333' }}>{result.raw_prediction_value}</span>
                            </p>
                        </div>

                        {result.prediction === 'high_risk' ? (
                            <p style={{ color: '#d32f2f', fontSize: '0.9rem', marginBottom: '20px' }}>
                                ⚠️ Clinical Alert: Consider further cardiovascular assessment for this patient.
                            </p>
                        ) : (
                            <p style={{ color: '#2e7d32', fontSize: '0.9rem', marginBottom: '20px' }}>
                                ✅ Patient is currently at low risk. Maintain a healthy lifestyle.
                            </p>
                        )}

                        <button 
                            onClick={closeModal} 
                            className="btn btn-block" 
                            style={{ backgroundColor: '#333', color: 'white', marginTop: '10px' }}
                        >
                            Close Result
                        </button>
                    </div>
                </div>
            )}
        </>
    );
}


const modalOverlayStyle = {
    position: 'fixed',
    top: 0,
    left: 0,
    width: '100vw',
    height: '100vh',
    backgroundColor: 'rgba(0, 0, 0, 0.6)',
    display: 'flex',
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 9999
};

const modalContentStyle = {
    backgroundColor: '#fff',
    padding: '30px',
    borderRadius: '10px',
    textAlign: 'center',
    boxShadow: '0 10px 25px rgba(0,0,0,0.2)',
    width: '90%',
    maxWidth: '400px'
};

export default Prediction;