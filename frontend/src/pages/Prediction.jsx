import { useState } from 'react';
import { toast } from 'react-toastify';

function Prediction() {
    // 1. Initialize State matching the Model's Input variables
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

    // Destructuring for easier access
    const { 
        age, sex, chestPainType, restingBP, 
        cholesterol, fastingBS, restingECG, 
        maxHR, exerciseAngina, oldpeak 
    } = formData;

    // 2. Handle input changes
    const onChange = (e) => {
        setFormData((prevState) => ({
            ...prevState,
            [e.target.name]: e.target.value
        }));
    };

    // 3. Handle form submission
    const onSubmit = (e) => {
        e.preventDefault();
        
        // Basic Validation
        if (!age || age <= 0) {
            toast.error('Please enter a valid Age (greater than 0).');
            document.getElementById('age').focus(); // ให้เคอร์เซอร์เด้งไปที่ช่องนั้น
            return;
        }
        
        if (!restingBP || restingBP <= 0) {
            toast.error('Please enter a valid Resting Blood Pressure (greater than 0).');
            document.getElementById('restingBP').focus();
            return;
        }
        
        if (!cholesterol || cholesterol <= 0) {
            toast.error('Please enter a valid Serum Cholesterol (greater than 0).');
            document.getElementById('cholesterol').focus();
            return;
        }
        
        if (!maxHR || maxHR <= 0) {
            toast.error('Please enter a valid Maximum Heart Rate (greater than 0).');
            document.getElementById('maxHR').focus();
            return;
        }

        // Prepare data for API (Convert strings to Numbers where necessary)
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

        console.log('Sending data to prediction API:', predictionData);
        toast.info('Processing prediction...');
        
        // TODO: Dispatch Redux Action or Axios Post to Backend (Flask/FastAPI) here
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
                        <button type="submit" className='btn btn-block'>Predict Risk</button>
                    </div>
                </form>
            </section>
        </>
    );
}

export default Prediction;