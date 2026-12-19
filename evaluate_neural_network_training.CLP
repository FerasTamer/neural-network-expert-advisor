;;; ===================================================================
;;; Neural Network Training Expert Advisor - CLIPS rule base
;;;
;;; Input : one (performance ...) fact describing a training run.
;;; Output: zero or more (advice ...) facts with a priority and a message.
;;;
;;; Thresholds are heuristics commonly used as rules of thumb. They are
;;; chosen to lie inside the input ranges offered by the Python GUI
;;; (see INPUT_RANGES in expert_engine.py), so every rule is reachable.
;;;
;;;   generalization gap = training-accuracy - validation-accuracy
;;; ===================================================================

(deftemplate performance
   (slot accuracy            (type FLOAT)   (range 0.0 1.0))
   (slot loss                (type FLOAT)   (range 0.0 ?VARIABLE))
   (slot training-accuracy   (type FLOAT)   (range 0.0 1.0))
   (slot validation-accuracy (type FLOAT)   (range 0.0 1.0))
   (slot epochs              (type INTEGER) (range 1 ?VARIABLE))
   (slot learning-rate       (type FLOAT)   (range 0.0 ?VARIABLE))
   (slot batch-size          (type INTEGER) (range 1 ?VARIABLE))
   (slot model-complexity    (type INTEGER) (range 1 ?VARIABLE)))

;;; Generalization gap rounded to 4 decimals, so decimal inputs such as
;;; 0.65 - 0.60 compare exactly against the 0.05 / 0.10 thresholds
;;; (raw float subtraction gives 0.05000000000000004).
(deffunction gap (?train ?val)
   (/ (round (* 10000 (- ?train ?val))) 10000.0))

;;; priority: 3 = high, 2 = medium, 1 = low (used only for display order)
(deftemplate advice
   (slot rule     (type SYMBOL))
   (slot category (type SYMBOL))
   (slot priority (type INTEGER) (range 1 3))
   (slot message  (type STRING)))

;;; -------------------------------------------------------------------
;;; Fit diagnostics (mutually exclusive by construction of the gap ranges)
;;; -------------------------------------------------------------------

(defrule overfitting
   "Large generalization gap: the model memorizes the training set."
   (performance (training-accuracy ?t) (validation-accuracy ?v&:(> (gap ?t ?v) 0.10)))
   =>
   (assert (advice (rule overfitting) (category fit) (priority 3)
      (message (str-cat "Overfitting: training accuracy exceeds validation accuracy by "
                        (format nil "%.2f" (gap ?t ?v))
                        ". Add regularization (dropout, L2 weight decay, data augmentation) or use early stopping.")))))

(defrule mild-generalization-gap
   "Moderate gap: not yet overfitting, but worth monitoring."
   (performance (training-accuracy ?t)
                (validation-accuracy ?v&:(and (> (gap ?t ?v) 0.05) (<= (gap ?t ?v) 0.10))))
   =>
   (assert (advice (rule mild-generalization-gap) (category fit) (priority 1)
      (message "Moderate generalization gap (0.05-0.10). Monitor validation metrics and consider light regularization."))))

(defrule underfitting
   "Low training accuracy with a small gap: the model cannot fit the data."
   (performance (training-accuracy ?t&:(< ?t 0.70))
                (validation-accuracy ?v&:(<= (gap ?t ?v) 0.05)))
   =>
   (assert (advice (rule underfitting) (category fit) (priority 3)
      (message "Underfitting: training accuracy is below 0.70. Increase model capacity, train longer, or reduce regularization."))))

(defrule validation-above-training
   "Validation clearly better than training is unusual and worth checking."
   (performance (training-accuracy ?t) (validation-accuracy ?v&:(> (gap ?v ?t) 0.05)))
   =>
   (assert (advice (rule validation-above-training) (category data) (priority 1)
      (message "Validation accuracy exceeds training accuracy by more than 0.05. Check for strong train-time regularization or overlap between training and validation data."))))

;;; -------------------------------------------------------------------
;;; Overall result
;;; -------------------------------------------------------------------

(defrule low-accuracy
   (performance (accuracy ?a&:(< ?a 0.80)))
   =>
   (assert (advice (rule low-accuracy) (category result) (priority 2)
      (message (str-cat "Evaluation accuracy " (format nil "%.2f" ?a)
                        " is below the 0.80 target. See the specific diagnostics for likely causes.")))))

(defrule high-loss-with-high-learning-rate
   "High loss while the step size is large points to unstable optimization."
   (performance (loss ?l&:(> ?l 0.5)) (learning-rate ?lr&:(> ?lr 0.01)))
   =>
   (assert (advice (rule high-loss-with-high-learning-rate) (category optimization) (priority 3)
      (message "High loss with a learning rate above 0.01: optimization may be unstable. Decrease the learning rate or use a learning-rate schedule."))))

(defrule high-loss-with-moderate-learning-rate
   (performance (loss ?l&:(> ?l 0.5)) (learning-rate ?lr&:(<= ?lr 0.01)))
   =>
   (assert (advice (rule high-loss-with-moderate-learning-rate) (category optimization) (priority 2)
      (message "High loss (> 0.5) with a moderate learning rate. Train longer, check data preprocessing and labels, or increase model capacity if the model underfits."))))

;;; -------------------------------------------------------------------
;;; Training schedule
;;; -------------------------------------------------------------------

(defrule many-epochs-with-gap
   (performance (epochs ?e&:(> ?e 50))
                (training-accuracy ?t) (validation-accuracy ?v&:(> (gap ?t ?v) 0.05)))
   =>
   (assert (advice (rule many-epochs-with-gap) (category schedule) (priority 2)
      (message "More than 50 epochs with a large generalization gap. Use early stopping on validation loss and keep the best checkpoint."))))

(defrule few-epochs-low-training-accuracy
   (performance (epochs ?e&:(< ?e 10))
                (training-accuracy ?t&:(< ?t 0.80))
                (validation-accuracy ?v&:(<= (gap ?t ?v) 0.05)))  ; not while overfitting
   =>
   (assert (advice (rule few-epochs-low-training-accuracy) (category schedule) (priority 2)
      (message "Fewer than 10 epochs and training accuracy below 0.80. The model may not have converged: train for more epochs."))))

;;; -------------------------------------------------------------------
;;; Hyper-parameters
;;; -------------------------------------------------------------------

(defrule very-high-learning-rate
   (performance (learning-rate ?lr&:(> ?lr 0.1)))
   =>
   (assert (advice (rule very-high-learning-rate) (category hyperparameters) (priority 2)
      (message "Learning rate above 0.1 is high for most optimizers and may cause divergence. Decrease it."))))

(defrule very-low-learning-rate
   (performance (learning-rate ?lr&:(< ?lr 0.00001)))
   =>
   (assert (advice (rule very-low-learning-rate) (category hyperparameters) (priority 2)
      (message "Learning rate below 1e-5 may make training very slow. Increase it."))))

(defrule small-batch-size
   (performance (batch-size ?b&:(< ?b 16)))
   =>
   (assert (advice (rule small-batch-size) (category hyperparameters) (priority 1)
      (message "Batch size below 16 gives noisy gradient estimates. Increase the batch size if memory allows."))))

(defrule large-batch-size
   (performance (batch-size ?b&:(> ?b 512)))
   =>
   (assert (advice (rule large-batch-size) (category hyperparameters) (priority 1)
      (message "Batch size above 512 can reduce generalization. Consider decreasing it."))))

;;; -------------------------------------------------------------------
;;; Model complexity (number of layers) - only advised together with a
;;; matching fit diagnosis, so it never contradicts the fit rules.
;;; -------------------------------------------------------------------

(defrule low-complexity-underfitting
   (performance (model-complexity ?m&:(< ?m 3))
                (training-accuracy ?t&:(< ?t 0.70))
                (validation-accuracy ?v&:(<= (gap ?t ?v) 0.05)))
   =>
   (assert (advice (rule low-complexity-underfitting) (category model) (priority 2)
      (message "Shallow model (fewer than 3 layers) that underfits. Add layers or neurons."))))

(defrule high-complexity-overfitting
   (performance (model-complexity ?m&:(> ?m 20))
                (training-accuracy ?t) (validation-accuracy ?v&:(> (gap ?t ?v) 0.10)))
   =>
   (assert (advice (rule high-complexity-overfitting) (category model) (priority 2)
      (message "Deep model (more than 20 layers) that overfits. Reduce depth/width or add stronger regularization."))))

;;; -------------------------------------------------------------------
;;; Fallback: runs last and only if no other advice was produced.
;;; -------------------------------------------------------------------

(defrule no-issues-detected
   (declare (salience -100))
   (performance)
   (not (advice))
   =>
   (assert (advice (rule no-issues-detected) (category result) (priority 1)
      (message "No issues detected by the rule base for these values."))))
