import {Link} from "react-router-dom";
import {FaSignInAlt, FaUser} from "react-icons/fa";

function Home() {
    return (
        <>
            <section className="heading">
                <h1>A Heart Failure Prediction System</h1>
                <p>Please choose from an option below</p>
            </section>

            <Link to='/login' className='btn btn-reverse btn-block'>
            <FaSignInAlt/> Login
            </Link>
            <Link to='/register' className='btn btn-block'>
            <FaUser/> Register
            </Link>
        </>
    )
}

export default Home;