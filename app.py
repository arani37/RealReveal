from flask import Flask, request, jsonify, render_template, session, redirect, url_for, flash
import numpy as np
import tensorflow as tf
import cv2
import os
import firebase_admin
from firebase_admin import credentials, auth
import logging
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
from pymongo import MongoClient
from bson import ObjectId
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)  # Force override existing environment variables

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Firebase configuration
firebase_config = {
    'FIREBASE_API_KEY': os.getenv('FIREBASE_API_KEY'),
    'FIREBASE_AUTH_DOMAIN': os.getenv('FIREBASE_AUTH_DOMAIN'),
    'FIREBASE_PROJECT_ID': os.getenv('FIREBASE_PROJECT_ID'),
    'FIREBASE_STORAGE_BUCKET': os.getenv('FIREBASE_STORAGE_BUCKET'),
    'FIREBASE_MESSAGING_SENDER_ID': os.getenv('FIREBASE_MESSAGING_SENDER_ID'),
    'FIREBASE_APP_ID': os.getenv('FIREBASE_APP_ID')
}

# Debug logging for Firebase config
logger.info("Firebase configuration:")
for key, value in firebase_config.items():
    if key == 'FIREBASE_API_KEY' and value:
        logger.info(f"{key}: ***{value[-4:]}")
    else:
        logger.info(f"{key}: {value}")

# Verify all required Firebase config values are present
missing_configs = [key for key, value in firebase_config.items() if not value]
if missing_configs:
    logger.error(f"Missing Firebase configuration values: {', '.join(missing_configs)}")
    raise ValueError(f"Missing required Firebase configuration values: {', '.join(missing_configs)}")

# Update app config
app.config.update(firebase_config)

# Add a context processor to make config available in all templates
@app.context_processor
def inject_config():
    return dict(config=app.config)

# Initialize Firebase Admin
cred = credentials.Certificate('firebase-credentials.json')
firebase_admin.initialize_app(cred)

# Initialize MongoDB
try:
    # Get MongoDB connection details from environment variables
    mongodb_uri = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
    mongodb_db = os.getenv('MONGODB_DB', 'deepfake_detection')
    
    # Create MongoDB client
    client = MongoClient(mongodb_uri)
    
    # Test the connection
    client.admin.command('ping')
    logger.info("Successfully connected to MongoDB!")
    
    # Get database
    db = client[mongodb_db]
    
    # Create indexes for better performance
    db.analyses.create_index([('user_id', 1), ('created_at', -1)])
    db.users.create_index([('uid', 1)], unique=True)
    
except Exception as e:
    logger.error(f"Error connecting to MongoDB: {str(e)}")
    raise

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load the deepfake detection model
try:
    model = tf.keras.models.load_model('model/deepfake_video_model.h5')
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    model = None

# Define constants
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

# Define the feature extractor (InceptionV3)
def build_feature_extractor():
    try:
        feature_extractor = tf.keras.applications.InceptionV3(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )
        preprocess_input = tf.keras.applications.inception_v3.preprocess_input

        inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
        preprocessed = preprocess_input(inputs)

        outputs = feature_extractor(preprocessed)
        return tf.keras.Model(inputs, outputs, name="feature_extractor")
    except Exception as e:
        logger.error(f"Error building feature extractor: {str(e)}")
        return None

feature_extractor = build_feature_extractor()

# Utility function to load and process video
def load_video(path, max_frames=0, resize=(IMG_SIZE, IMG_SIZE)):
    try:
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, resize)
            frame = frame[:, :, [2, 1, 0]]
            frames.append(frame)

            if len(frames) == max_frames:
                break
        cap.release()
        return np.array(frames)
    except Exception as e:
        logger.error(f"Error loading video: {str(e)}")
        return None

# Function to crop the center square of a video frame
def crop_center_square(frame):
    try:
        y, x = frame.shape[0:2]
        min_dim = min(y, x)
        start_x = (x // 2) - (min_dim // 2)
        start_y = (y // 2) - (min_dim // 2)
        return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]
    except Exception as e:
        logger.error(f"Error cropping frame: {str(e)}")
        return None

# Utility function to prepare video for prediction
def prepare_single_video(frames):
    try:
        frames = frames[None, ...]
        frame_mask = np.zeros(shape=(1, MAX_SEQ_LENGTH,), dtype="bool")
        frame_features = np.zeros(shape=(1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")

        for i, batch in enumerate(frames):
            video_length = batch.shape[0]
            length = min(MAX_SEQ_LENGTH, video_length)
            for j in range(length):
                frame_features[i, j, :] = feature_extractor.predict(batch[None, j, :])
            frame_mask[i, :length] = 1  # 1 = not masked, 0 = masked

        return frame_features, frame_mask
    except Exception as e:
        logger.error(f"Error preparing video: {str(e)}")
        return None, None

def verify_token(id_token):
    try:
        decoded_token = auth.verify_id_token(id_token)
        return decoded_token
    except Exception as e:
        logger.error(f"Error verifying token: {str(e)}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login')
def login_page():
    if 'user' in session:
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register')
def register_page():
    if 'user' in session:
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/api/login', methods=['POST'])
def login():
    try:
        data = request.get_json()
        if not data or 'idToken' not in data:
            return jsonify({'success': False, 'error': 'No ID token provided'}), 400

        # Verify the ID token
        try:
            decoded_token = auth.verify_id_token(data['idToken'])
            uid = decoded_token['uid']
            email = decoded_token.get('email', '')
            name = decoded_token.get('name', '')
            picture = decoded_token.get('picture', '')
        except Exception as e:
            app.logger.error(f"Token verification failed: {str(e)}")
            return jsonify({'success': False, 'error': 'Invalid token'}), 401

        # Get or create user in MongoDB
        user = db.users.find_one({'uid': uid})
        if not user:
            user = {
                'uid': uid,
                'email': email,
                'name': name,
                'picture': picture,
                'created_at': datetime.utcnow(),
                'last_login': datetime.utcnow()
            }
            db.users.insert_one(user)
        else:
            # Update last login and user info
            db.users.update_one(
                {'uid': uid},
                {
                    '$set': {
                        'last_login': datetime.utcnow(),
                        'email': email,
                        'name': name,
                        'picture': picture
                    }
                }
            )

        # Set session
        session['user'] = uid
        session.permanent = True

        return jsonify({
            'success': True,
            'redirect': url_for('index')
        })

    except Exception as e:
        app.logger.error(f"Login error: {str(e)}")
        return jsonify({'success': False, 'error': 'An error occurred during login'}), 500

@app.route('/api/register', methods=['POST'])
def register():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        id_token = data.get('idToken')
        name = data.get('name')
        
        if not id_token:
            return jsonify({'success': False, 'error': 'No ID token provided'}), 400
        
        try:
            # Verify the ID token
            decoded_token = auth.verify_id_token(id_token)
            uid = decoded_token['uid']
        except auth.InvalidIdTokenError:
            return jsonify({'success': False, 'error': 'Invalid ID token'}), 401
        except auth.ExpiredIdTokenError:
            return jsonify({'success': False, 'error': 'ID token has expired'}), 401
        except auth.RevokedIdTokenError:
            return jsonify({'success': False, 'error': 'ID token has been revoked'}), 401
        except Exception as e:
            logger.error(f"Token verification error: {str(e)}")
            return jsonify({'success': False, 'error': 'Token verification failed'}), 401
        
        try:
            # Get user info from Firebase
            user = auth.get_user(uid)
        except auth.UserNotFoundError:
            return jsonify({'success': False, 'error': 'User not found'}), 404
        except Exception as e:
            logger.error(f"Error getting user info: {str(e)}")
            return jsonify({'success': False, 'error': 'Failed to get user information'}), 500
        
        try:
            # Check if user already exists
            if db.users.find_one({'uid': uid}):
                return jsonify({
                    'success': True,
                    'redirect': url_for('index')
                })
            
            # Create new user document
            user_data = {
                'uid': uid,
                'email': user.email,
                'name': name or user.display_name or user.email.split('@')[0],
                'created_at': datetime.utcnow(),
                'last_login': datetime.utcnow()
            }
            db.users.insert_one(user_data)
        except Exception as e:
            logger.error(f"Database error: {str(e)}")
            return jsonify({'success': False, 'error': 'Database operation failed'}), 500
        
        # Set session data
        session['user'] = uid
        session['user_name'] = name or user.display_name or user.email.split('@')[0]
        session['user_email'] = user.email
        
        return jsonify({
            'success': True,
            'redirect': url_for('index')
        })
        
    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        return jsonify({'success': False, 'error': 'Internal server error'}), 500

@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('user_name', None)
    session.pop('user_email', None)
    return redirect(url_for('index'))

@app.route('/upload')
def upload():
    if 'user' not in session:
        return redirect(url_for('index'))
    return render_template('upload.html')

@app.route('/history')
def history():
    if 'user' not in session:
        return redirect(url_for('index'))

    try:
        # Get query parameters
        page = int(request.args.get('page', 1))
        per_page = 10
        result_filter = request.args.get('result', 'all')
        date_filter = request.args.get('date', 'all')

        # Build query
        query = {'user_id': session['user']}  # session['user'] is already the uid
        if result_filter != 'all':
            query['result'] = result_filter.upper()
        if date_filter != 'all':
            now = datetime.utcnow()
            if date_filter == 'today':
                start_date = datetime(now.year, now.month, now.day)
            elif date_filter == 'week':
                start_date = now - timedelta(days=now.weekday())
            elif date_filter == 'month':
                start_date = datetime(now.year, now.month, 1)
            query['created_at'] = {'$gte': start_date}

        # Get total count for pagination
        total = db.analyses.count_documents(query)
        total_pages = (total + per_page - 1) // per_page

        # Ensure page is within valid range
        if page < 1:
            page = 1
        elif page > total_pages and total_pages > 0:
            page = total_pages

        # Get analyses for current page
        analyses = list(db.analyses.find(query)
                       .sort('created_at', -1)
                       .skip((page - 1) * per_page)
                       .limit(per_page))

        # Format dates and add additional info
        for analysis in analyses:
            analysis['created_at'] = analysis['created_at'].strftime('%Y-%m-%d %H:%M:%S')
            analysis['confidence_percentage'] = f"{analysis['confidence'] * 100:.1f}%"
            analysis['result_class'] = analysis['result'].lower()

        return render_template('history.html',
                             analyses=analyses,
                             page=page,
                             total_pages=total_pages,
                             result_filter=result_filter,
                             date_filter=date_filter)

    except Exception as e:
        logger.error(f"Error in history route: {str(e)}")
        # Return empty results instead of error
        return render_template('history.html',
                             analyses=[],
                             page=1,
                             total_pages=0,
                             result_filter='all',
                             date_filter='all')

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({'error': 'No video file selected'}), 400

    try:
        # Check if model is loaded
        if model is None:
            logger.error("Model not loaded")
            return jsonify({'error': 'Model not available'}), 500

        # Check if feature extractor is loaded
        if feature_extractor is None:
            logger.error("Feature extractor not loaded")
            return jsonify({'error': 'Feature extractor not available'}), 500

        # Save video file
        filename = secure_filename(video_file.filename)
        video_path = os.path.join(UPLOAD_FOLDER, filename)
        video_file.save(video_path)
        logger.info(f"Video saved to {video_path}")

        # Extract frames and predict
        frames = load_video(video_path)
        if frames is None:
            logger.error("Failed to load video frames")
            return jsonify({'error': 'Error processing video'}), 500
            
        logger.info(f"Loaded {len(frames)} frames from video")
            
        frame_features, frame_mask = prepare_single_video(frames)
        if frame_features is None or frame_mask is None:
            logger.error("Failed to prepare video features")
            return jsonify({'error': 'Error preparing video for prediction'}), 500
        
        logger.info("Video features prepared successfully")
        
        # Make prediction
        try:
            prediction = model.predict([frame_features, frame_mask])[0]
            result = 'FAKE' if prediction >= 0.51 else 'REAL'
            confidence = float(prediction)
            logger.info(f"Prediction made: {result} with confidence {confidence}")
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return jsonify({'error': 'Error making prediction'}), 500
        
        # Save analysis to database
        try:
            analysis = {
                'user_id': session['user'],
                'video_name': filename,
                'video_path': video_path,
                'result': result,
                'confidence': confidence,
                'created_at': datetime.utcnow()
            }
            db.analyses.insert_one(analysis)
            logger.info("Analysis saved to database")
        except Exception as e:
            logger.error(f"Error saving to database: {str(e)}")
            # Continue even if database save fails
        
        # Clean up video file
        try:
            os.remove(video_path)
            logger.info(f"Temporary video file removed: {video_path}")
        except Exception as e:
            logger.error(f"Error removing temporary file: {str(e)}")
            # Continue even if cleanup fails

        return jsonify({
            'result': result,
            'confidence': confidence
        })

    except Exception as e:
        logger.error(f"Error in predict: {str(e)}")
        # Clean up video file if it exists
        try:
            if 'video_path' in locals():
                os.remove(video_path)
        except:
            pass
        return jsonify({'error': str(e)}), 500

@app.route('/analysis/<analysis_id>')
def analysis_details(analysis_id):
    if 'user' not in session:
        return redirect(url_for('index'))

    try:
        # Convert string ID to ObjectId
        analysis_id = ObjectId(analysis_id)
        
        # Get analysis from database
        analysis = db.analyses.find_one({
            '_id': analysis_id,
            'user_id': session['user']  # session['user'] is already the uid
        })

        if not analysis:
            flash('Analysis not found', 'error')
            return redirect(url_for('history'))

        # Format the analysis data for display
        analysis['created_at'] = analysis['created_at'].strftime('%Y-%m-%d %H:%M:%S')
        analysis['confidence_percentage'] = f"{analysis['confidence'] * 100:.1f}%"
        analysis['result_class'] = analysis['result'].lower()

        return render_template('analysis_details.html', analysis=analysis)

    except Exception as e:
        logger.error(f"Error in analysis_details: {str(e)}")
        flash('Error loading analysis details', 'error')
        return redirect(url_for('history'))

@app.route('/analysis/<analysis_id>', methods=['DELETE'])
def delete_analysis(analysis_id):
    if 'user' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    try:
        # Convert string ID to ObjectId
        analysis_id = ObjectId(analysis_id)
        
        result = db.analyses.delete_one({
            '_id': analysis_id,
            'user_id': session['user']  # session['user'] is already the uid
        })

        if result.deleted_count:
            return jsonify({'success': True})
        else:
            return jsonify({'error': 'Analysis not found'}), 404

    except Exception as e:
        logger.error(f"Error deleting analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500

def extract_frames(video_path, max_frames=30):
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)

        for i in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (224, 224))
                frame = frame / 255.0
                frames.append(frame)

        cap.release()
        return frames
    except Exception as e:
        logger.error(f"Error extracting frames: {str(e)}")
        return None

@app.route('/test-db')
def test_db():
    try:
        # Test users collection
        users_count = db.users.count_documents({})
        
        # Test analyses collection
        analyses_count = db.analyses.count_documents({})
        
        return jsonify({
            "status": "success",
            "message": "MongoDB connection is working!",
            "collections": {
                "users": users_count,
                "analyses": analyses_count
            }
        })
    except Exception as e:
        logger.error(f"Database test error: {str(e)}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/profile')
def profile():
    if 'user' not in session:
        return redirect(url_for('login_page'))
    
    try:
        # Get user data from MongoDB
        user = db.users.find_one({'uid': session['user']})  # session['user'] is already the uid
        if not user:
            flash('User not found', 'error')
            return redirect(url_for('logout'))
        
        # Get user statistics
        total_analyses = db.analyses.count_documents({'user_id': session['user']})
        real_videos = db.analyses.count_documents({
            'user_id': session['user'],
            'result': 'REAL'
        })
        fake_videos = db.analyses.count_documents({
            'user_id': session['user'],
            'result': 'FAKE'
        })
        
        # Get recent analyses
        recent_analyses = list(db.analyses.find(
            {'user_id': session['user']}
        ).sort('created_at', -1).limit(5))
        
        # Format recent analyses data
        for analysis in recent_analyses:
            analysis['created_at'] = analysis['created_at'].strftime('%Y-%m-%d %H:%M:%S')
            analysis['confidence_percentage'] = f"{analysis['confidence'] * 100:.1f}%"
            analysis['result_class'] = analysis['result'].lower()
        
        # Calculate accuracy if there are analyses
        accuracy = None
        if total_analyses > 0:
            accuracy = (real_videos / total_analyses) * 100
        
        # Format user data
        user['created_at'] = user['created_at'].strftime('%Y-%m-%d %H:%M:%S')
        user['last_login'] = user['last_login'].strftime('%Y-%m-%d %H:%M:%S')
        
        return render_template('profile.html',
                             user=user,
                             total_analyses=total_analyses,
                             real_videos=real_videos,
                             fake_videos=fake_videos,
                             accuracy=accuracy,
                             recent_analyses=recent_analyses)
                             
    except Exception as e:
        logger.error(f"Error in profile route: {str(e)}")
        flash('Error loading profile', 'error')
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
