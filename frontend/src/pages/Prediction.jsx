import { useState } from 'react';
import { toast } from 'react-toastify';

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
        oldpeak: ''
    });

    // สร้าง State สำหรับสถานะ Loading และ Result (ผลลัพธ์)
    const [isLoading, setIsLoading] = useState(false);
    const [result, setResult] = useState(null);

    // กระจายตัวแปร (Destructuring) ให้เรียกใช้ง่ายๆ
    const { 
        age, sex, chestPainType, restingBP, 
        cholesterol, fastingBS, restingECG, 
        maxHR, exerciseAngina, oldpeak 
    } = formData;

    // 2. ฟังก์ชันเมื่อมีการพิมพ์ข้อมูล
    const onChange = (e) => {
        setFormData((prevState) => ({
            ...prevState,
            [e.target.name]: e.target.value
        }));
        // ซ่อนผลลัพธ์เก่าเมื่อมีการแก้ไขข้อมูลใหม่
        if (result) setResult(null);
    };

    // 3. ฟังก์ชันล้างข้อมูล (Clear)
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
            oldpeak: ''
        });
        setResult(null); 
        toast.info('Form cleared', { autoClose: 1000 });
    };

    // 4. ฟังก์ชันปิดหน้าต่างผลลัพธ์
    const closeModal = () => {
        setResult(null);
    };

    // 5. ฟังก์ชันเมื่อกดปุ่ม Predict (Submit)
    const onSubmit = (e) => {
        e.preventDefault();
        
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
            Oldpeak: Number(oldpeak)
        };

        console.log('Sending data to API:', predictionData);
        setIsLoading(true);
        toast.info('Processing prediction...', { autoClose: 1500 });

        // จำลองการเรียก API ด้วย setTimeout 2 วินาที
        setTimeout(() => {
            const mockProbability = (Math.random() * 100).toFixed(2);
            const mockPrediction = mockProbability > 50 ? 'high_risk' : 'low_risk';
            
            const apiResponse = {
                prediction: mockPrediction,
                probability: parseFloat(mockProbability)
            };

            setResult(apiResponse);
            setIsLoading(false);
            
            if(apiResponse.prediction === 'high_risk') {
                toast.warning('High risk detected!');
            } else {
                toast.success('Low risk result.');
            }
        }, 2000); 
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

             {/* ========== Modal Popup Section (หน้าต่างแสดงผลกลางจอ) ========== */}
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
                            Status: <span style={{color: result.prediction === 'high_risk' ? '#d32f2f' : '#2e7d32'}}>{result.prediction === 'high_risk' ? 'HIGH RISK' : 'LOW RISK'}</span>
                        </p>
                        
                        <div style={{ margin: '20px 0', padding: '15px', backgroundColor: '#f5f5f5', borderRadius: '8px' }}>
                            <p style={{ margin: 0, fontSize: '0.9rem', color: '#666' }}>Probability of Heart Disease</p>
                            <p style={{ fontSize: '2rem', fontWeight: 'bold', margin: '5px 0', color: '#333' }}>
                                {result.probability}%
                            </p>
                        </div>

                        {result.prediction === 'high_risk' && (
                            <p style={{ color: '#d32f2f', fontSize: '0.9rem', marginBottom: '20px' }}>
                                * Clinical Alert: Consider further cardiovascular assessment for this patient.
                            </p>
                        )}

                        <button 
                            onClick={closeModal} 
                            className="btn btn-block" 
                            style={{ backgroundColor: '#333', marginTop: '10px' }}
                        >
                            Close Result
                        </button>
                    </div>
                </div>
            )}
        </>
    );
}

// ===== CSS สำหรับ Modal =====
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