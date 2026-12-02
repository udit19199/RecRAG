Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=07560a86c4eea7d2 ===
Gold sentences and facts:
Sentence 0: In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat . These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively . In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
  Fact 0.0: In healthy adults there are two normal heart sounds.
  Fact 0.1: The two normal heart sounds are often described as a lub and a dub (or dup).
  Fact 0.2: The two normal heart sounds occur in sequence with each heartbeat.
  Fact 0.3: The first heart sound (S) is produced by the closing of the atrioventricular valves.
  Fact 0.4: The second heart sound (S) is produced by the closing of the semilunar valves.
  Fact 0.5: The closing of the atrioventricular valves and the semilunar valves produces the first and second heart sounds, respectively.
  Fact 0.6: In addition to the normal sounds, a variety of other sounds may be present.
  Fact 0.7: The other sounds that may be present include heart murmurs, adventitious sounds, and gallop rhythms labeled S and S.

Retrieved items:
<item 1>
Heart sounds
Aortic valve ( to aorta ) right second intercostal space upper right sternal border Pulmonary valve ( to pulmonary trunk ) left second intercostal space upper
left sternal border Erb 's point Left third intercostal space left sternal border Tricuspid valve ( to right ventricle ) left fourth , fifth intercostal spaces
lower left sternal border Mitral valve ( to left ventricle ) left fifth intercostal space left midclavicular line Recording heart sounds ( edit ) Using
electronic stethoscopes , it is possible to record heart sounds via direct output to an external recording device , such as a laptop or MP3 recorder . The same
connection can be used to listen to the previously recorded auscultation through the stethoscope headphones , allowing for more detailed study of murmurs and
other heart sounds , for general research as well as evaluation of a particular patient 's condition .
</item 1>

<item 2>
Heart sounds
Main article : Third heart sound Rarely , there may be a third heart sound also called a protodiastolic gallop , ventricular gallop , or informally the ``
Kentucky '' gallop as an onomatopoeic reference to the rhythm and stress of S1 followed by S2 and S3 together ( S1 = Ken ; S2 = tuck ; S3 = y ) . `` lub - dub -
ta '' or `` slosh - ing - in '' If new , indicates heart failure or volume overload . It occurs at the beginning of diastole after S2 and is lower in pitch than
S1 or S2 as it is not of valvular origin . The third heart sound is benign in youth , some trained athletes , and sometimes in pregnancy but if it re-emerges
later in life it may signal cardiac problems , such as a failing left ventricle as in dilated congestive heart failure ( CHF ) . S3 is thought to be caused by
the oscillation of blood back and forth between the walls of the ventricles initiated by blood rushing in from the atria .
</item 2>

<item 3>
Heart sounds
Murmurs may be physiological ( benign ) or pathological ( abnormal ) . Abnormal murmurs can be caused by stenosis restricting the opening of a heart valve ,
resulting in turbulence as blood flows through it . Abnormal murmurs may also occur with valvular insufficiency ( regurgitation ) , which allows backflow of
blood when the incompetent valve closes with only partial effectiveness . Different murmurs are audible in different parts of the cardiac cycle , depending on
the cause of the murmur . Contents ( hide ) 1 Primary heart sounds 2 Extra heart sounds 3 Murmurs 3.1 Effects of breathing 3.2 Interventions that change murmurs
4 Other abnormal sounds 5 Surface anatomy 6 Recording heart sounds 7 See also 8 Notes and references 9 External links Primary heart sounds ( edit ) Normal heart
sounds are associated with heart valves closing : S ( edit ) The first heart sound , or S , forms the `` lub '' of `` lub - dub '' and is composed of components
M ( mitral valve closure ) and T ( tricuspid valve closure ) . Normally M precedes T slightly .
</item 3>

<item 4>
Heart sounds
wikipedia.org/w/index.php?title=Heart_sounds&oldid=830133817 '' Categories : Cardiology Audible medical signs Symptoms and signs : Cardiac Hidden categories :
Articles with hAudio microformats Talk Contents About Wikipedia Български Català Čeština Deutsch Eesti Español Euskara فارسی 한국어 Hrvatski Bahasa Indonesia
Italiano עברית Basa Jawa Nederlands Norsk nynorsk Português Svenska ไทย 中文 12 more Edit links This page was last edited on 12 March 2018 , at 23 : 20 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
Heart sounds
Heart sounds - wikipedia Heart sounds Jump to : navigation , search Normal heart sounds Normal heart sounds as heard with a stethoscope Problems playing this
file ? See media help . 72 BPM Heart sound Front of thorax , showing surface relations of bones , lungs ( purple ) , pleura ( blue ) , and heart ( red outline )
. The locations of best auscultation for each heart valve are labeled with `` M '' , `` T '' , `` A '' , and `` P '' . First heart sound : caused by
atrioventricular valves - Mitral ( M ) and Tricuspid ( T ) . Second heart sound caused by semilunar valves -- Aortic ( A ) and Pulmonary / Pulmonic ( P ) .
Diagram showing relations of opened heart to front of thoracic wall . Ant . Anterior segment of tricuspid valve . A O. Aorta . A.P. Anterior papillary muscle .
In . Innominate artery . L.C.C. Left common carotid artery . L.S. Left subclavian artery . L.V. Left ventricle . P.A. Pulmonary artery .
</item 5>

<item 6>
Heart sounds
law Cardiac function curve Venous return curve Wiggers diagram Pressure volume diagram Ultrasound Fractional shortening = ( End - diastolic dimension End -
systolic dimension ) / End - diastolic dimension Aortic valve area calculation Ejection fraction Cardiac index Heart rate Cardiac pacemaker Chronotropic ( Heart
rate ) Dromotropic ( Conduction velocity ) Inotropic ( Contractility ) Bathmotropic ( Excitability ) Lusitropic ( Relaxation ) Conduction Conduction system
Cardiac electrophysiology Action potential cardiac atrial ventricular Effective refractory period Pacemaker potential Electrocardiography P wave PR interval QRS
complex QT interval ST segment T wave U wave Hexaxial reference system Chamber pressure Central venous Right atrial ventricular pulmonary artery wedge Left
atrial ventricular Aortic Other Ventricular remodeling Vascular system / Hemodynamics Blood flow Compliance Vascular resistance Pulse Perfusion Blood pressure
Pulse pressure Systolic Diastolic Mean arterial pressure Jugular venous pressure Portal venous pressure Regulation of BP Baroreflex Kinin -- kallikrein system
Renin -- angiotensin system Vasoconstrictors Vasodilators Autoregulation Myogenic mechanism Tubuloglomerular feedback
</item 6>

<item 7>
Heart sounds
The reason the third heart sound does not occur until the middle third of diastole is probably that during the early part of diastole , the ventricles are not
filled sufficiently to create enough tension for reverberation . It may also be a result of tensing of the chordae tendineae during rapid filling and expansion
of the ventricle . In other words , an S3 heart sound indicates increased volume of blood within the ventricle . An S3 heart sound is best heard with the bell -
side of the stethoscope ( used for lower frequency sounds ) . A left - sided S3 is best heard in the left lateral decubitus position and at the apex of the
heart , which is normally located in the 5th left intercostal space at the midclavicular line . A right - sided S3 is best heard at the lower - left sternal
border . The way to distinguish between a left and right - sided S3 is to observe whether it increases in intensity with inhalation or exhalation . A right -
sided S3 will increase on inhalation , while a left - sided S3 will increase on exhalation .
</item 7>

<item 8>
Heart sounds
Normally M precedes T slightly . It is caused by the closure of the atrioventricular valves , i.e. tricuspid and mitral ( bicuspid ) , at the beginning of
ventricular contraction , or systole . When the ventricles begin to contract , so do the papillary muscles in each ventricle . The papillary muscles are
attached to the cusps or leaflets of the tricuspid and mitral valves via chordae tendineae ( heart strings ) . When the papillary muscles contract , the chordae
tendineae become tense and thereby prevent the backflow of blood into the lower pressure environment of the atria . The chordae tendineae act a bit like the
strings on a parachute , and allow the leaflets of the valve to balloon up into the atria slightly , but not so much as to evert the cusp edges and allow back
flow of blood . It is the pressure created from ventricular contraction that closes the valve , not the papillary muscles themselves . The contraction of the
ventricle begins just prior to AV valves closing and prior to the semilunar valves opening .
</item 8>

<item 9>
Heart sounds
S3 can be a normal finding in young patients but is generally pathologic over the age of 40 . The most common cause of pathologic S3 is congestive heart failure
. Main article : Fourth heart sound S4 when audible in an adult is called a presystolic gallop or atrial gallop . This gallop is produced by the sound of blood
being forced into a stiff or hypertrophic ventricle . `` ta - lub - dub '' or `` a-stiff - wall '' It is a sign of a pathologic state , usually a failing or
hypertrophic left ventricle , as in systemic hypertension , severe valvular aortic stenosis , and hypertrophic cardiomyopathy . The sound occurs just after
atrial contraction at the end of diastole and immediately before S1 , producing a rhythm sometimes referred to as the `` Tennessee '' gallop where S4 represents
the `` Ten - '' syllable . It is best heard at the cardiac apex with the patient in the left lateral decubitus position and holding his breath . The combined
presence of S3 and S4 is a quadruple gallop , also known as the `` Hello - Goodbye '' gallop .
</item 9>

<item 10>
Heart sounds
The sudden tensing of the chordae tendineae and the squeezing of the ventricles against closed semilunar valves , sends blood rushing back toward the atria ,
and the parachute - like valves catch the rush of blood in their leaflets causing the valve to snap shut . The S1 sound results from reverberation within the
blood associated with the sudden block of flow reversal by the valves . The delay of T1 even more than normally causes the split S1 which is heard in a right
bundle branch blockage . The second heart sound , or S , forms the `` dub '' of `` lub - dub '' and is composed of components A ( aortic valve closure ) and P (
pulmonary valve closure ) . Normally A precedes P especially during inspiration where a split of S can be heard . It is caused by the closure of the semilunar
valves ( the aortic valve and pulmonary valve ) at the end of ventricular systole and the beginning of ventricular diastole . As the left ventricle empties ,
its pressure falls below the pressure in the aorta .
</item 10>

<item 11>
Heart sounds
See also ( edit ) Pulse Physical examination Precordial examination Benign pediatric heart murmur Iambic pentameter , a metre in poetry which follows a similar
rhythm to the human heartbeat Pulsatile tinnitus - hearing a heartbeat sound in one or both ears Notes and references ( edit ) Jump up ^
https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ `` thrill '' . Medline Plus
Medical Dictionary . Jump up ^ Bernstein , Lenny ( 2016 - 01 - 02 ) , `` Heart doctors are listening for clues to the future of their stethoscopes '' ,
Washington Post . External links ( edit ) University of Michigan Heart Sound and Murmur Library . Auscultation Assistant . UCLA Heart Sounds - Heart Murmurs .
practicalclinicalskills.com Physiology of the cardiovascular system Heart Cardiac output Cardiac cycle Cardiac output Heart rate Stroke volume Stroke volume End
- diastolic volume End - systolic volume Afterload Preload Frank -- Starling law Cardiac function curve Venous return curve Wiggers diagram Pressure volume
diagram Ultrasound Fractional
</item 11>

<item 12>
Heart sounds
Aortic blood flow quickly reverses back toward the left ventricle , catching the pocket - like cusps of the aortic valve , and is stopped by aortic valve
closure . Similarly , as the pressure in the right ventricle falls below the pressure in the pulmonary artery , the pulmonary valve closes . The S sound results
from reverberation within the blood associated with the sudden block of flow reversal . Splitting of S2 , also known as physiological split , normally occurs
during inhalation because the decrease in intrathoracic pressure increases the time needed for pulmonary pressure to exceed that of the right ventricular
pressure . A widely split S2 can be associated with several different cardiovascular conditions , including left bundle branch block , pulmonary stenosis , and
atrial septal defect . Extra heart sounds ( edit ) The rarer extra heart sounds form gallop rhythms and are heard in both normal and abnormal situations .
</item 12>

<item 13>
Heart sounds
Yet , though obvious using echocardiography visualization , probably about 20 % of cases of mitral regurgitation do not produce an audible murmur . Stenosis of
the aortic valve is typically the next most common heart murmur , a systolic ejection murmur . This is more common in older adults or in those individuals
having a two - leaflet , not a three - leaflet , aortic valve . Regurgitation through the aortic valve , if marked , is sometimes audible to a practiced ear
with a high quality , especially electronically amplified , stethoscope . Generally , this is a very rarely heard murmur , even though aortic valve
regurgitation is not so rare . Aortic regurgitation , though obvious using echocardiography visualization , usually does not produce an audible murmur .
Stenosis of the mitral valve , if severe , also rarely produces an audible , low frequency soft rumbling murmur , best recognized by a practiced ear using a
high quality , especially electronically amplified , stethoscope .
</item 13>

<item 14>
Heart sounds
At rapid heart rates , S3 and S4 may merge to produce a summation gallop , sometimes referred to as S7 . Atrial contraction must be present for production of an
S4 . It is absent in atrial fibrillation and in other rhythms in which atrial contraction does not precede ventricular contraction . Murmurs ( edit )
Auscultogram from normal and abnormal heart sounds . Heart murmurs are produced as a result of turbulent flow of blood strong enough to produce audible noise .
They are usually heard as a whooshing sound . The term murmur only refers to a sound believed to originate within blood flow through or near the heart ; rapid
blood velocity is necessary to produce a murmur . Most heart problems do not produce any murmur and most valve problems also do not produce an audible murmur .
Murmurs can be heard in many situations in adults without major congenital heart abnormalities : Regurgitation through the mitral valve is by far the most
commonly heard murmur , producing a pansystolic / holosystolic murmur which is sometimes fairly loud to a practiced ear , even though the volume of regurgitant
blood flow may be quite small .
</item 14>

<item 15>
Heart sounds
Other audible murmurs are associated with abnormal openings between the left ventricle and right heart or from the aortic or pulmonary arteries back into a
lower pressure heart chamber . Gradations of Murmurs ( Defined based on use of an acoustic , not a high - fidelity amplified electronic stethoscope ) Grade
Description Grade 1 Very faint , heard only after listener has `` tuned in '' ; may not be heard in all positions . Only heard if the patient `` bears down ''
or performs the Valsalva maneuver . Grade 2 Quiet , but heard immediately after placing the stethoscope on the chest . Grade 3 Moderately loud . Grade 4 Loud ,
with palpable thrill ( a tremor or vibration felt on palpation ) Grade 5 Very loud , with thrill . May be heard when stethoscope is partly off the chest . Grade
6 Very loud , with thrill . May be heard with stethoscope entirely off the chest . Though several different cardiac conditions can cause heart murmurs , the
murmurs can change markedly with the severity of the cardiac disease .
</item 15>

<item 16>
Heart sounds
This is a characteristic scratching , creaking , high - pitched sound emanating from the rubbing of both layers of inflamed pericardium . It is the loudest in
systole , but can often be heard at the beginning and at the end of diastole . It is very dependent on body position and breathing , and changes from hour to
hour . Surface anatomy ( edit ) The aortic area , pulmonic area , tricuspid area and mitral area are areas on the surface of the chest where the heart is
auscultated . Heart sounds result from reverberation within the blood associated with the sudden block of flow reversal by the valves closing . Because of this
, auscultation to determine function of a valve is usually not performed at the position of the valve , but at the position to where the sound waves reverberate
.
</item 16>

<item 17>
Heart sounds
Phalen maneuver ) Shoulder ( Adson 's sign ) GALS screen Neurological Mental state Mini -- mental state examination Cranial nerve examination Upper limb
neurological examination Neonatal Apgar score Ballard Maturational Assessment Gynecological Well - woman examination Vaginal examination Breast examination
Cervical motion tenderness Assessment and plan Medical diagnosis Differential diagnosis Symptoms and signs relating to the cardiovascular system ( R00 -- R03 ,
785 ) Chest pain Referred pain Angina Aerophagia Auscultation Heart sounds Split S2 S3 S4 Gallop rhythm Heart murmur Systolic Diastolic Continuous Pericardial
friction rub Heart click Bruit carotid Pulse Tachycardia Bradycardia Pulsus tardus et parvus Pulsus paradoxus doubled Pulsus bisferiens Dicrotic pulse Pulsus
bigeminus Pulsus alternans Pulse deficit Vascular disease Gangrene Other Palpitations Apex beat Cœur en sabot Jugular venous pressure Cannon A waves Hyperaemia
Shock Cardiogenic Hypovolemic Distributive Septic Neurogenic Retrieved from `` https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Heart sounds
Therefore , left - sided murmurs generally decrease in intensity during inhalation . Increasing venous blood return to the right side of the heart by raising a
patient 's legs to a 45 - degree while lying supine produces similar effect which occurs during inhalation . Inhalation can also produce a non-pathological
split S2 which will be heard upon auscultation . With exhalation , the opposite haemodynamic changes occur : left - sided murmurs generally increase in
intensity with exhalation . Interventions that change murmurs ( edit ) Main article : Heart murmur There are a number of interventions that can be performed
that alter the intensity and characteristics of abnormal heart sounds . These interventions can differentiate the different heart sounds to more effectively
obtain a diagnosis of the cardiac anomaly that causes the heart sound . Other abnormal sounds ( edit ) Clicks -- Heart clicks are short , high - pitched sounds
that can be appreciated with modern non-invasive imaging techniques . Rubs -- The pericardial friction rub can be heard in pericarditis , an inflammation of the
pericardium , the sac surrounding the heart .
</item 18>

<item 19>
Heart sounds
L.V. Left ventricle . P.A. Pulmonary artery . R.A. Right atrium . R.V. Right ventricle . V.S. Ventricular septum . Heart sounds are the noises generated by the
beating heart and the resultant flow of blood through it . Specifically , the sounds reflect the turbulence created when the heart valves snap shut . In cardiac
auscultation , an examiner may use a stethoscope to listen for these unique and distinct sounds that provide important auditory data regarding the condition of
the heart . In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat .
These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively
. In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
Heart murmurs are generated by turbulent flow of blood , which may occur inside or outside the heart .
</item 19>

<item 20>
Heart sounds
An astute physician can sometimes diagnose cardiac conditions with some accuracy based largely on the murmur , related physical examination , and experience
with the relative frequency of different heart conditions . However , with the advent of better quality and wider availability of echocardiography and other
techniques , heart status can be recognized and quantified much more accurately than formerly possible with only a stethoscope , examination , and experience .
Another advantage to the use of the echocardiogram is that the devices can be hand held . Effects of breathing ( edit ) Inhalation decreases intrathoracic
pressure which allows more venous blood to return to the right heart ( pulling blood into the right side of the heart via a vacuum - like effect ) . Therefore ,
right - sided heart murmurs generally increase in intensity with inhalation . The decreased ( more negative ) intrathoracic pressure has an opposite effect on
the left side of the heart , making it harder for the blood to exit into circulation . Therefore , left - sided murmurs generally decrease in intensity during
inhalation .
</item 20>
=== END ITEM id=07560a86c4eea7d2 ===

=== ITEM id=d1732e472f603f4f ===
Gold sentences and facts:
Sentence 0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting , a feat matched only by fellow Australian Heath Ledger 32 years later ; Finch had suffered a fatal heart attack in mid-January . Beatrice Straight set another record by becoming the actor with the shortest performance ever in a film to win an acting Oscar , with only five minutes and two seconds of screen - time in Network . Network , along with All the President 's Men , were the two biggest champs of the ceremony with four Oscars each , but Best Picture and Best Director ultimately went to Rocky .
  Fact 0.0: This Academy Awards ceremony is notable for Peter Finch becoming the first posthumous winner of an Oscar for acting.
  Fact 0.1: Peter Finch's posthumous acting Oscar was matched only by fellow Australian Heath Ledger, 32 years later.
  Fact 0.2: Peter Finch had suffered a fatal heart attack in mid-January.
  Fact 0.3: Beatrice Straight set a record as the actor with the shortest performance ever in a film to win an acting Oscar.
  Fact 0.4: Beatrice Straight's performance in Network had only five minutes and two seconds of screen time.
  Fact 0.5: Beatrice Straight won an acting Oscar for her performance in Network.
  Fact 0.6: Network and All the President's Men were the two biggest winners of the ceremony.
  Fact 0.7: Network won four Oscars.
  Fact 0.8: All the President's Men won four Oscars.
  Fact 0.9: Best Picture and Best Director ultimately went to Rocky.

Retrieved items:
<item 1>
The 49th Academy Awards took place March 28, 1977, at Los Angeles’s Dorothy Chandler Pavilion, hosted by Richard Pryor, Ellen Burstyn, Jane Fonda, and Warren
Beatty. *Rocky* won Best Picture and Best Director for John G. Avildsen. *Network* and *All the President’s Men* led with four wins each. Peter Finch became the
first posthumous acting Oscar winner; Beatrice Straight won for a 5-minute performance
</item 1>

<item 2>
49th Academy Awards
Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch , Walter Walter Mirisch ( AMPAS President ) Gave opening remarks welcoming guests to the
awards ceremony Chase , Chevy Chevy Chase Explains the voting rules to the public O'Neal , Tatum Tatum O'Neal Presenter of the award for Best Supporting Actor
Feldman , Marty Marty Feldman Presenter of the Short Films Awards Scheider , Roy Roy Scheider Presenter of the Special Achievement Award Keller , Marthe Marthe
Keller Presenter of the award for Best Art Direction Ali , Muhammad Muhammad Ali Sylvester Stallone Presenters of the award for Best Supporting Actress Holden ,
William William Holden Presenter of the award for Best Film Editing Skelton , Red Red Skelton Presenter of the award for Best Sound Tyson , Cicely Cicely Tyson
Presenter of the Irving G. Thalberg Memorial Award to Pandro S. Berman Sutherland , Donald Donald Sutherland Presenter of the award for Best Cinematography
Bailey , Pearl Pearl Bailey Presenter of the award for Best Foreign Language Film Ann - Margret Presenter of the Music Awards Hellman , Lillian Lillian Hellman
Presenter of the Documentary Awards Diamond ,
</item 2>

<item 3>
Producer Deeley said Carr’s energetic, seemingly selfless promotion persuaded Universal that *The Deer Hunter* was significant and helped secure Oscar
nominations. Ebert predicted its Best Picture win; both critics foresaw Christopher Walken winning Supporting Actor, though they disagreed on lead acting
awards. Deeley said Warren Beatty led opposition, while Jane Fonda criticized the film without having seen it. Vietnam War protesters denounced it outside the
1979 Oscars; clashes led to 13 arrests. An anxious Robert De N
</item 3>

<item 4>
49th Academy Awards
Mitchell , Richard Tyler and Douglas Williams A Star Is Born -- Robert Glass , Robert Knudson , Tom Overton and Dan Wallin Best Foreign Language Film Best
Costume Design Black and White in Color ( Côte d'Ivoire ) Cousin Cousine ( France ) Jacob the Liar ( East Germany ) Nights and Days ( Poland ) Seven Beauties (
Italy ) Fellini 's Casanova -- Danilo Donati Bound for Glory -- William Ware Theiss The Incredible Sarah -- Anthony Mendleson The Passover Plot -- Mary Wills
The Seven - Per - Cent Solution -- Alan Barrett Best Art Direction Best Cinematography All the President 's Men -- Art Direction : George Jenkins ; Set
Decoration : George Gaines The Incredible Sarah -- Art Direction : Elliot Scott ; Set Decoration : Norman Reynolds The Last Tycoon -- Art Direction : Gene
Callahan and Jack T. Collis ; Set Decoration : Jerry Wunderlich Logan 's Run -- Art Direction : Dale Hennesy ; Set Decoration : Robert De Vestel The Shootist --
Art Direction : Robert F. Boyle ; Set Decoration : Arthur Jeph Parker Bound for Glory -- Haskell Wexler King Kong -- Richard H.
</item 4>

<item 5>
49th Academy Awards
The two events conflicted again five years later in 1982 . Contents ( hide ) 1 Winners and nominees 1.1 Special Achievement Award 1.2 Irving G. Thalberg
Memorial Award 1.3 Multiple nominations and awards 2 Presenters and performers 2.1 Presenters 2.2 Performers 3 See also 4 References Winners and Nominees ( edit
) Peter Finch , Best Actor winner Faye Dunaway , Best Actress winner Jason Robards , Best Supporting Actor winner Beatrice Straight , Best Supporting Actress
winner Winners are listed first , highlighted in boldface and indicated with a double dagger ( ) . Best Picture Best Director Rocky -- Robert Chartoff and Irwin
Winkler , producers All the President 's Men -- Walter Coblenz , producer Bound for Glory -- Robert F. Blumofe and Harold Leventhal , producers Network --
Howard Gottfried , producer Taxi Driver -- Julia Phillips and Michael Phillips , producers John G. Avildsen -- Rocky Alan J.
</item 5>

<item 6>
*Summer of ’42* was both a commercial and critical success. Screenwriter Herman Raucher said his 10% share of gross, plus book royalties, continued to pay his
bills. The film received more than a dozen award nominations, including two Golden Globe and five Oscar nominations, and won the 1972 Oscar and 1971 BAFTA for
Michel Legrand’s music. Stanley Kubrick was a fan and featured it on a television in *The Shining*.
</item 6>

<item 7>
49th Academy Awards
49th Academy Awards - wikipedia 49th Academy Awards Jump to : navigation , search 49th Academy Awards Date March 28 , 1977 Site Dorothy Chandler Pavilion Los
Angeles , California , U.S. Hosted by Richard Pryor Ellen Burstyn Jane Fonda Warren Beatty Produced by William Friedkin Directed by Marty Pasetta Highlights
Best Picture Rocky Most awards All the President 's Men and Network ( 4 ) Most nominations Network and Rocky ( 10 ) TV in the United States Network ABC Duration
3 hours , 38 minutes ← 48th Academy Awards 50th → The 49th Academy Awards were presented Monday , March 28 , 1977 , at the Dorothy Chandler Pavilion in Los
Angeles , California . The ceremonies were presided over by Richard Pryor , Ellen Burstyn , Jane Fonda , and Warren Beatty . This Academy Awards ceremony is
notable for Peter Finch becoming the first posthumous winner of an Oscar for acting , a feat matched only by fellow Australian Heath Ledger 32 years later ;
Finch had suffered a fatal heart attack in mid-January .
</item 7>

<item 8>
The Deer Hunter
In addition , the film was nominated in four other categories : Best Actor in a Leading Role -- Robert De Niro ( lost to Jon Voight for Coming Home ) Best
Actress in a Supporting Role -- Meryl Streep ( lost to Maggie Smith for California Suite ) Best Cinematography -- Vilmos Zsigmond ( lost to Néstor Almendros for
Days of Heaven ) Best Writing , Screenplay Written Directly for the Screen -- Michael Cimino , Deric Washburn , Louis Garfinkle and Quinn Redeker ( lost to
Robert C. Jones , Waldo Salt and Nancy Dowd for Coming Home ) Golden globes ( edit ) Cimino won the film 's only Golden Globe Award for Best Director . Other
nominations the film included Best Motion Picture -- Drama , De Niro for Best Motion Picture Actor -- Drama , Walken for Best Motion Picture Actor in a
Supporting Role , Streep for Best Motion Picture Actress in a Supporting Role , and Washburn for Best Screenplay -- Motion Picture . Complete list of awards (
edit ) Award Recipients and nominees Result 51st Academy Awards Academy Award for Best Picture Barry Spikings , Michael Deeley ,
</item 8>

<item 9>
49th Academy Awards
Lillian Lillian Hellman Presenter of the Documentary Awards Diamond , Neil Neil Diamond Presenter of the award for Best Original Song Mailer , Norman Norman
Mailer Presenter of the Writing Awards Moreau , Jeanne Jeanne Moreau Presenter of the award for Best Director Dobson , Tamara Tamara Dobson Presenter of the
award for Best Costume Design Ullmann , Liv Liv Ullmann Presenter of the award for Best Actor Fletcher , Louise Louise Fletcher Presenter of the award for Best
Actress Nicholson , Jack Jack Nicholson Presenter of the award for Best Picture Performers ( edit ) Name Role Performed Conti , Bill Bill Conti Musical arranger
and conductor Orchestral Ann - Margret , Ann - Margret Performer `` Magic Circle ( It All Started in Someone 's Head ) `` Albert , Edward Edward Albert
Performer `` A World That Never Was '' from Half a House Vereen , Ben Ben Vereen Performer `` Gonna Fly Now '' from Rocky Jones , Tom Tom Jones Performer ``
Come to Me '' from The Pink Panther Strikes Again Vivante , Tony Tony Vivante Performer `` Ave Satani '' from The Omen Streisand ,
</item 9>

<item 10>
49th Academy Awards
USA -- Barbara Kopple Hollywood on Trial -- David Helpern Off the Edge -- Michael Firth People of the Wind -- Anthony Howarth and David Koff Volcano : An
Inquiry into the Life and Death of Malcolm Lowry -- Donald Brittain and John Kramer Number Our Days -- Lynne Littman and Barbara Myerhoff American Shoeshine
Blackwood The End of the Road Universe Best Live Action Short Film Best Animated Short Film In the Region of Ice -- Peter Werner Kudzu -- Marjorie Anne Short
The Morning Spider -- Julian Chagrin and Claude Chagrin Nightlife -- Claire Wilbur and Robin Lehman Number One -- Dyan Cannon and Vince Cannon Leisure --
Suzanne Baker Dedalo -- Manfredo Manfredi The Street -- Caroline Leaf and Guy Glover Best Original Score Best Original Song Score or Adaptation Score The Omen
-- Jerry Goldsmith Obsession -- Bernard Herrmann ( posthumous nomination ) The Outlaw Josey Wales -- Jerry Fielding Taxi Driver -- Bernard Herrmann ( posthumous
nomination ) Voyage of the Damned -- Lalo Schifrin Bound for Glory -- Leonard Rosenman Bugsy Malone -- Paul Williams A Star Is Born -- Roger Kellaway Best
Original Song Best Sound ``
</item 10>

<item 11>
49th Academy Awards
Christian Szell Burt Young -- Rocky as Paulie Pennino Beatrice Straight -- Network as Louise Schumacher Jane Alexander -- All the President 's Men as Judy
Graham Hoback Jodie Foster -- Taxi Driver as Iris Steensma Lee Grant -- Voyage of the Damned as Lillian Rosen Piper Laurie -- Carrie as Margaret White Best
Screenplay Written Directly for the Screen Best Screenplay Based on Material from Another Medium Network -- Paddy Chayefsky Cousin Cousine -- Jean - Charles
Tacchella and Danièle Thompson The Front -- Walter Bernstein Rocky -- Sylvester Stallone Seven Beauties -- Lina Wertmüller All the President 's Men -- William
Goldman based on the book by Carl Bernstein and Bob Woodward Bound for Glory -- Robert Getchell based on the book by Woody Guthrie Fellini 's Casanova --
Federico Fellini and Bernardino Zapponi based on the autobiography Histoire de ma vie by Giacomo Casanova The Seven - Per - Cent Solution -- Nicholas Meyer
based on his novel Voyage of the Damned -- David Butler and Steve Shagan based on the book by Gordon Thomas and Max Morgan Witts Best Documentary Feature Best
Documentary Short Subject Harlan County , USA -- Barbara
</item 11>

<item 12>
49th Academy Awards
Kline Logan 's Run -- Ernest Laszlo Network -- Owen Roizman A Star Is Born -- Robert L. Surtees Best Film Editing Rocky -- Richard Halsey and Scott Conrad All
the President 's Men -- Robert L. Wolfe Bound for Glory -- Robert C. Jones and Pembroke J. Herring Network -- Alan Heim Two - Minute Warning -- Eve Newman and
Walter Hannemann Special Achievement Award ( edit ) Carlo Rambaldi , Glen Robinson , and Frank Van der Veer for the visual effects of King Kong L.B.
</item 12>

<item 13>
The Deer Hunter
51st Academy Awards ( edit ) The Deer Hunter won five Oscars at the 51st Academy Awards in 1979 : Best Picture -- Barry Spikings , Michael Deeley , Michael
Cimino and John Peverall ( John Wayne 's final public appearance was to present the award ) Best Director -- Michael Cimino Best Actor in a Supporting Role --
Christopher Walken Best Film Editing -- Peter Zinner Best Sound -- Richard Portman , William McCaughey , Aaron Rochin and Darin Knight .
</item 13>

<item 14>
49th Academy Awards
producers John G. Avildsen -- Rocky Alan J. Pakula -- All the President 's Men Ingmar Bergman -- Face to Face Sidney Lumet -- Network Lina Wertmüller -- Seven
Beauties Best Actor Best Actress Peter Finch -- Network as Howard Beale Robert De Niro -- Taxi Driver as Travis Bickle Giancarlo Giannini -- Seven Beauties as
Pasqualino William Holden -- Network as Max Schumacher Sylvester Stallone -- Rocky as Rocky Balboa Faye Dunaway -- Network as Diana Christensen Marie -
Christine Barrault -- Cousin Cousine as Marthe Talia Shire -- Rocky as Adriana Pennino Sissy Spacek -- Carrie as Carrie White Liv Ullmann -- Face to Face as
Jenny Isaksson Best Supporting Actor Best Supporting Actress Jason Robards -- All the President 's Men as Ben Bradlee Ned Beatty -- Network as Arthur Jensen
Burgess Meredith -- Rocky as `` Mickey '' Goldmill Laurence Olivier -- Marathon Man as Dr.
</item 14>

<item 15>
The Deer Hunter
and most controversial , major theatrical films to be critical of the American involvement in Vietnam following 1975 when the war officially ended . While the
film opened the same year as Hal Ashby 's Coming Home , Sidney Furie 's The Boys in Company C , and Ted Post 's Go Tell the Spartans , it was the first film
about Vietnam to reach a wide audience and critical acclaim , culminating in the winning of the Oscar for Best Picture .
</item 15>

<item 16>
Gerald Ford
Buckley Ronald Reagan Harold Stassen Third party and independent candidates American Party Nominee Thomas J. Anderson American Independent Party Nominee Lester
Maddox Communist Party Nominee Gus Hall VP nominee Jarvis Tyner Libertarian Party Nominee Roger MacBride VP nominee David Bergland People 's Party Nominee
Margaret Wright VP nominee Benjamin Spock Prohibition Party Nominee Ben Bubar VP nominee Earl Dodge Socialist Workers Party Nominee Peter Camejo VP nominee
Willie Mae Reid U.S. Labor Party Nominee Lyndon LaRouche Other 1976 elections : House Senate Gubernatorial Theodore Roosevelt Award winners 1967 : Eisenhower
1968 : Saltonstall 1969 : White 1970 : Hovde 1971 : Kraft Jr . 1972 : Holland 1973 : Bradley 1974 : Owens 1975 : Ford 1976 : Hamilton 1977 : Bradley 1978 :
Zornow 1979 : Chandler 1980 : Cooley 1981 : Linkletter 1982 : Cosby 1983 : Palmer 1984 : Lawrence 1985 : Fleming 1986 : Bush 1987 : Zable 1988 : Not presented
1989 : Ebert 1990 :
</item 16>

<item 17>
The Deer Hunter
Michael Deeley , Michael Cimino , John Peverall Nominated BAFTA Award for Best Direction Michael Cimino Nominated BAFTA Award for Best Actor in a Leading Role
Robert De Niro Nominated BAFTA Award for Best Actress in a Leading Role Meryl Streep Nominated BAFTA Award for Best Original Screenplay Deric Washburn , Michael
Cimino , Louis Garfinkle , Quinn K. Redeker Nominated BAFTA Award for Best Actor in a Supporting Role Christopher Walken Nominated BAFTA Award for Best Editing
Peter Zinner Won BAFTA Award for Best Cinematography Vilmos Zsigmond Won BAFTA Award for Best Sound Richard Portman , William McCaughey , Aaron Rochin , Darin
Knight Nominated Directors Guild of America Awards 1978 Directors Guild of America Award for Outstanding Directing -- Feature Film Michael Cimino Won 36th
Golden Globe Awards Golden Globe Award for Best Motion Picture -- Drama Barry Spikings Nominated Golden Globe Award for Best Director Michael Cimino Won Golden
Globe Award for Best Actor -- Motion Picture Drama Robert De Niro Nominated Golden Globe Award for Best Screenplay Deric Washburn Nominated Golden Globe Award
for Best Supporting Actor -- Motion Picture Christopher Walken
</item 17>

<item 18>
Summer of '42
On this point , Raucher said in May 2002 that his ten percent of the gross , in addition to royalties from book sales , `` has paid bills ever since . '' As
well as being a commercial success , Summer of ' 42 also received rave critical reviews . It went on to be nominated for over a dozen awards , including Golden
Globe Awards for `` Best Motion Picture -- Drama '' and `` Best Director '' , and five Academy Award nominations for Best Original Music Score , Best
Cinematography , Best Editing , Best Writing - Story and Best Screenplay . Ultimately , the film won two awards : the 1972 44th Academy Awards Oscar for
Original Dramatic Score , and the 1971 BAFTA Anthony Asquith Award for Film Music , both to Michel Legrand . It counted among its fans Stanley Kubrick , who had
the film play on a television in a scene in The Shining .
</item 18>

<item 19>
49th Academy Awards
Beatrice Straight set another record by becoming the actor with the shortest performance ever in a film to win an acting Oscar , with only five minutes and two
seconds of screen - time in Network . Network , along with All the President 's Men , were the two biggest champs of the ceremony with four Oscars each , but
Best Picture and Best Director ultimately went to Rocky . Piper Laurie was nominated for Best Supporting Actress for Carrie ( 1976 ) , her first role since her
Best Actress - nominated performance in The Hustler ( 1961 ) , thus being nominated for two consecutive roles , fifteen years apart . Network became the second
film ( after A Streetcar Named Desire ) to win three acting Oscars , and the last , as of the 90th Academy Awards , to receive five acting nominations . It was
also the eleventh of fifteen films ( to date ) to receive nominations in all four acting categories . This year 's Academy Awards is also notable for the first
ever female nominee for Best Director , Lina Wertmüller for Seven Beauties .
</item 19>

<item 20>
The Deer Hunter
( 1968 ) Midnight Cowboy ( 1969 ) Patton ( 1970 ) The French Connection ( 1971 ) The Godfather ( 1972 ) The Sting ( 1973 ) The Godfather Part II ( 1974 ) One
Flew Over the Cuckoo 's Nest ( 1975 ) 1976 -- 2000 Rocky ( 1976 ) Annie Hall ( 1977 ) The Deer Hunter ( 1978 ) Kramer vs. Kramer ( 1979 ) Ordinary People ( 1980
) Chariots of Fire ( 1981 ) Gandhi ( 1982 ) Terms of Endearment ( 1983 ) Amadeus ( 1984 ) Out of Africa ( 1985 ) Platoon ( 1986 ) The Last Emperor ( 1987 ) Rain
Man ( 1988 ) Driving Miss Daisy ( 1989 ) Dances with Wolves ( 1990 ) The Silence of the Lambs ( 1991 ) Unforgiven ( 1992 ) Schindler 's List ( 1993 ) Forrest
Gump ( 1994 ) Braveheart ( 1995 ) The English Patient ( 1996 ) Titanic (
</item 20>
=== END ITEM id=d1732e472f603f4f ===

=== ITEM id=e141645d9c200c1f ===
Gold sentences and facts:
Sentence 0: Stone tools were made from a variety of stones . For example , flint and chert were shaped ( or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell , antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make pottery . Agriculture was developed and certain animals were domesticated as well .
  Fact 0.0: Stone tools were made from a variety of stones.
  Fact 0.1: Flint and chert were shaped, or chipped, for use as cutting tools and weapons.
  Fact 0.2: Basalt and sandstone were used for ground stone tools.
  Fact 0.3: Basalt and sandstone were used for ground stone tools such as quern-stones.
  Fact 0.4: Wood, bone, shell, and antler (deer) were widely used materials.
  Fact 0.5: Other materials were widely used as well.
  Fact 0.6: During the most recent part of the period, sediments such as clay were used to make pottery.
  Fact 0.7: Agriculture was developed.
  Fact 0.8: Certain animals were domesticated.

Retrieved items:
<item 1>
The Stone Age was a prehistoric era, lasting roughly 3.4 million years and ending between 8700 and 2000 BCE as metalworking emerged. Stone tools varied across
hunter-gatherer societies and environments. After the last Ice Age, rising seas and changing food sources prompted adaptation: microliths enabled efficient
composite tools, supporting intensified hunting and fishing and more complex settlements, such as Lepenski Vir. Dog domestication as a hunting companion
probably began during this Epip
</item 1>

<item 2>
In the Neolithic, expanded plant harvesting encouraged widespread use of ground and polished stone tools. Settlements such as Skara Brae had stone furnishings
and indoor sanitation, while large structures included Jericho’s towers and walls, Stonehenge, and Malta’s Ġgantija temples (c. 3600–2500 BCE), among the oldest
surviving freestanding structures. Long-distance trade brought exotic goods. Such projects required resources and cooperation; whether they fostered elites and
social hierarch
</item 2>

<item 3>
Stone Age
The species who made the Pliocene tools remains unknown . Fragments of Australopithecus garhi , Australopithecus aethiopicus and Homo , possibly Homo habilis ,
have been found in sites near the age of the Gona tools . End of the Stone Age Innovation of the technique of smelting ore ended the Stone Age and began the
Bronze Age . The first most significant metal manufactured was bronze , an alloy of copper and tin , each of which was smelted separately . The transition from
the Stone Age to the Bronze Age was a period during which modern people could smelt copper , but did not yet manufacture bronze , a time known as the Copper Age
, or more technically the Chalcolithic , `` copper - stone '' age . The Chalcolithic by convention is the initial period of the Bronze Age . The Bronze Age was
followed by the Iron Age . The transition out of the Stone Age occurred between 6000 BCE and 2500 BCE for much of humanity living in North Africa and Eurasia .
</item 3>

<item 4>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 4>

<item 5>
The Stone Age, spanning roughly 2.6 million years ago to the emergence of metalworking, covers most of human technological history. Archaeologists study stone
and other tools, environments, art, settlements, and societies, using regional chronologies such as Paleolithic–Neolithic and Africa’s Early, Middle, and Later
Stone Ages. Hunter-gatherers developed diverse technologies, shelters, and symbolic practices; the Neolithic brought farming, domestication, pottery, polished
tools, larger settlements, trade,
</item 5>

<item 6>
The Stone Age concept focuses on the societies and people associated with stone tools, but its dates vary by region and remain disputed. Some groups never
developed metalworking and continued using stone tools until contact with technologically advanced cultures. Created for European archaeological cultures, the
term may not fit parts of the Indies and Oceania, where stone tools remained in use until colonisation. Early archaeologists also used contemporary tribes to
illustrate ancient ways of life; applying “Stone Age” to people today is controversial.
</item 6>

<item 7>
Stone Age
This was the first Holocene extinction event . It possibly forced modification in the dietary habits of the humans of that age and with the emergence of
agricultural practices , plant - based foods also became a regular part of the diet . A number of factors have been suggested for the extinction : certainly
over-hunting , but also deforestation and climate change . The net effect was to fragment the vast ranges required by the large animals and extinguish them
piecemeal in each fragment . Shelter and habitat Around 2 million years ago , Homo habilis is believed to have constructed the first man - made structure in
East Africa , consisting of simple arrangements of stones to hold branches of trees in position . A similar stone circular arrangement believed to be around
380,000 years old was discovered at Terra Amata , near Nice , France . ( Concerns about the dating have been raised , see Terra Amata ) . Several human habitats
dating back to the Stone Age have been discovered around the globe , including : A tent - like structure inside a cave near the Grotte du Lazaret , Nice ,
France .
</item 7>

<item 8>
The Stone Age spans roughly 2.5–2.6 million years ago to 10,000 BCE, covering about 99% of human technological history. Lower Paleolithic communities used
simple stone tools; Homo erectus likely also worked wood and bone. Neanderthals cared for elders and buried the dead, while early symbolic behavior remains
debated. In the Upper Paleolithic (about 50,000–10,000 years ago), modern humans spread widely, stone technologies advanced, and art
</item 8>

<item 9>
Stone Age archaeology studies how tools were made through lithic analysis and experimental replicas, alongside evidence from geology, fossils, pollen, and
scientific dating. Its focus is ultimately the people and societies, not tools alone. Stone tools included chipped flint and chert and ground basalt and
sandstone; people also used wood, bone, shell, and antler. Later, pottery, agriculture, and animal domestication emerged. The period spans cultures associated
with the Upper Paleolithic, Mesolithic
</item 9>

<item 10>
Stone Age
Stone Age artifacts include tools used by modern humans and by their predecessor species in the genus Homo , and possibly by the earlier partly contemporaneous
genera Australopithecus and Paranthropus . Bone tools were used during this period as well but are rarely preserved in the archaeological record . The Stone Age
is further subdivided by the types of stone tools in use . The Stone Age is the first of the three - age system of archaeology , which divides human
technological prehistory into three periods : The Stone Age The Bronze Age The Iron Age Contents ( hide ) 1 Historical significance 2 Stone Age in archaeology
2.1 Beginning of the Stone Age 2.2 End of the Stone Age 2.3 Concept of the Stone Age 2.4 Three - stage system 2.5 Problem of the transitions 3 Chronology 3.1
Three - age chronology 3.1. 1 Lower Paleolithic 3.1. 1.1 Oldowan in Africa 3.1. 1.2 Oldowan out of Africa 3.1. 1.3 Acheulean in Africa 3.1.
</item 10>

<item 11>
The Stone Age is the earliest period in archaeology’s three-age system, preceding the Bronze and Iron Ages. It is defined by stone tools used by modern humans,
earlier Homo species, and possibly Australopithecus and Paranthropus. Bone tools were also used but are rarely preserved. The period is subdivided according to
stone-tool types, and its chronology includes phases such as the Paleolithic, Oldowan, and Acheulean.
</item 11>

<item 12>
The Stone Age broadly coincided with the evolution of Homo, likely beginning in East Africa’s Rift Valley. Grasslands extending from southern Africa through the
Rift, North Africa and Asia provided a habitat for tool-using hominins; Homo erectus became a tool-dependent savanna dweller. Possible tool-marked bones date to
3.4 million years ago; the oldest excavated stone tools, from Lomekwi 3, Kenya, date to 3.3 million years ago. Homo
</item 12>

<item 13>
Stone Age
Stone Age - wikipedia Stone Age Jump to : navigation , search For other uses , see Stone Age ( disambiguation ) . Ġgantija temples in Gozo , Malta . Some of the
world 's oldest free - standing structures . The Stone Age ↑ before Homo ( Pliocene ) Paleolithic Lower Paleolithic Late Stone Age Homo Control of fire Stone
tools Middle Paleolithic Middle Stone Age Homo neanderthalensis Homo sapiens Recent African origin of modern humans Upper Paleolithic Late Stone Age Behavioral
modernity , Atlatl , Origin of the domestic dog Epipaleolithic Mesolithic Microliths , Bow , Canoe Natufian Khiamian Tahunian Heavy Neolithic Shepherd Neolithic
Trihedral Neolithic Pre-Pottery Neolithic Neolithic Neolithic Revolution , Domestication Pottery Neolithic Pottery ↓ Chalcolithic The Stone Age was a broad
prehistoric period during which stone was widely used to make implements with an edge , a point , or a percussion surface . The period lasted roughly 3.4
million years and ended between 8700 BCE and 2000 BCE with the advent of metalworking .
</item 13>

<item 14>
Stone Age
The 1981 film Quest for Fire by Jean - Jacques Annaud tells the story of a group of early homo sapiens searching for their lost fire . A 21st - century series ,
Chronicles of Ancient Darkness by Michelle Paver tells of two New Stone Age children fighting to fulfil a prophecy and save their clan . See also Homo Ice Age
Life timeline List of Stone Age art Megalith Nature timeline Pleistocene Prehistoric warfare Timeline of the Stone Age Notes ^ Jump up to :
https://web.archive.org/web/20100818123718/http://www.nhm.ac.uk/about-us/news/2010/august/oldest-tool-use-and-meat-eating-revealed75831.html Jump up ^ Ko ,
Kwang Hyun ( 2016 ) . `` Origins of human intelligence : The chain of tool - making and brain evolution '' ( PDF ) . Anthropological Notebooks. 22 ( 1 ) : 5 --
22 . Jump up ^ Barham & Mitchell 2008 , p. 106 Jump up ^ Barham & Mitchell 2008 , p.
</item 14>

<item 15>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 15>

<item 16>
Stone Age
The Americas notably did not develop a widespread behavior of smelting Bronze or Iron after the Stone Age period , although the technology existed . Stone tool
manufacture continued even after the Stone Age ended in a given area . In Europe and North America , millstones were in use until well into the 20th century ,
and still are in many parts of the world . Concept of the Stone Age The terms `` Stone Age '' , `` Bronze Age '' , and `` Iron Age '' were never meant to
suggest that advancement and time periods in prehistory are only measured by the type of tool material , rather than , for example , social organization , food
sources exploited , adaptation to climate , adoption of agriculture , cooking , settlement and religion . Like pottery , the typology of the stone tools
combined with the relative sequence of the types in various regions provide a chronological framework for the evolution of man and society . They serve as
diagnostics of date , rather than characterizing the people or the society . Lithic analysis is a major and specialised form of archaeological investigation .
It involves the measurement of the stone tools to determine their typology , function and the technology involved .
</item 16>

<item 17>
The material lists sources on the Stone Age: the 1920 *Encyclopedia Americana* article; Robert A. Giusepi’s 2000 overview; D.R. Kowalski’s pieces on hand axes
and habitats; African archaeology and anthropology organizations; and the Smithsonian’s August 2016 interactive Human Timeline. Related topics include the
three-age system, prehistoric and stone-tool technology, and Stone Age periods and regional variants, from the Lower Paleolithic through the Neolithic.
</item 17>

<item 18>
Stone Age
Its beginnings are roughly contemporaneous with the European Upper Paleolithic . It lasts until historical times and this includes cultures corresponding to
Mesolithic and Neolithic in other regions . Material culture Tools Stone tools were made from a variety of stones . For example , flint and chert were shaped (
or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell ,
antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make
pottery . Agriculture was developed and certain animals were domesticated as well . Some species of non-primates are able to use stone tools , such as the sea
otter , which breaks abalone shells with them . Primates can both use and manufacture stone tools . This combination of abilities is more marked in apes and men
, but only men , or more generally Hominans , depend on tool use for survival .
</item 18>

<item 19>
The Stone Age is classified in two overlapping systems—the Three-Age and Three-Stage systems—which describe the same artifacts and technologies but vary by
region and period. In 1929, archaeologists A. J. H. Goodwin and Clarence van Riet Lowe proposed the Three-Stage system: relative, floating-date Earlier and
Later Stone Ages, alongside the unchanged Middle Stone Age, which they distinguished from the Mesolithic. In sub-Saharan Africa, ironworking was developed
independently or introduced from the north
</item 19>

<item 20>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 20>
=== END ITEM id=e141645d9c200c1f ===
