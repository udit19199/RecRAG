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

=== ITEM id=6872e85ab0e76fdb ===
Gold sentences and facts:
Sentence 0: Rosyth Dockyard is a large naval dockyard on the Firth of Forth at Rosyth, Fife, Scotland, owned by Babcock Marine, which formerly undertook refitting of Royal Navy surface vessels and submarines.
  Fact 0.0: Rosyth Dockyard is a large naval dockyard
  Fact 0.1: Rosyth Dockyard is on the Firth of Forth
  Fact 0.2: Rosyth Dockyard is at Rosyth, Fife, Scotland
  Fact 0.3: Rosyth Dockyard is owned by Babcock Marine
  Fact 0.4: Rosyth Dockyard formerly undertook refitting of Royal Navy surface vessels
  Fact 0.5: Rosyth Dockyard formerly undertook refitting of Royal Navy submarines
Sentence 1: The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.
  Fact 1.0: The Queen Elizabeth class is a class of two aircraft carriers
  Fact 1.1: The Queen Elizabeth class aircraft carriers belong to the United Kingdom's Royal Navy

Retrieved items:
<item 1>
Queen Elizabeth-class aircraft carrier
The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.

 The first,  , was named on 4 July 2014, with her ship commissioning planned for 2017, and an initial operating capability expected in 2018.

 The second, HMS "Prince of Wales" , is scheduled to be launched around Summer 2017, followed by commissioning in 2020 and service thereafter.

 On 5 September 2014, at the NATO 2014 Wales summit, the Prime Minister David Cameron announced that the second carrier would be brought into service, ending
years of uncertainty surrounding its future.

 This was confirmed by the November 2015 Government Strategic Defence Review, with both carriers entering service, one being available at any time.
</item 1>

<item 2>
St Vincent-class battleship
The "St Vincent"-class battleships were a group of three dreadnought battleships built for the Royal Navy in the first decade of the 20th century.

 The sister ships spent their entire careers assigned to the Home and Grand Fleets. Aside from participating in the Battle of Jutland in May 1916 and the
inconclusive Action of 19 August several months later, their service during the First World War generally consisted of routine patrols and training in the North
Sea.

 "Vanguard" was destroyed in 1917 by a magazine explosion with the near total loss of her crew.

 The remaining pair were obsolete by the end of the war in 1918, and spent their remaining time either in reserve or as training ships before being sold for
scrap in the early 1920s.
</item 2>

<item 3>
Rosyth Dockyard
Rosyth Dockyard is a large naval dockyard on the Firth of Forth at Rosyth, Fife, Scotland, owned by Babcock Marine, which formerly undertook refitting of Royal
Navy surface vessels and submarines.

 Before its privatisation in the 1990s it was formally the Royal Naval Dockyard Rosyth.

 Its primary role is now as integration site for the Royal Navy's newest aircraft carriers - the "Queen Elizabeth"-class.
</item 3>

<item 4>
HMS Illustrious (87)
HMS "Illustrious" was the lead ship of her class of aircraft carriers built for the Royal Navy before World War II.

 Her first assignment after completion and working up was with the Mediterranean Fleet, in which her aircraft's most notable achievement was sinking one Italian
battleship and badly damaging two others during the Battle of Taranto in late 1940.

 Two months later the carrier was crippled by German dive bombers and was repaired in the United States.

 After sustaining damage on the voyage home in late 1941 by a collision with her sister ship "Formidable" , "Illustrious" was sent to the Indian Ocean in early
1942 to support the invasion of Vichy French Madagascar (Operation Ironclad).

 After returning home in early 1943, the ship was given a lengthy refit and briefly assigned to the Home Fleet.

 She was transferred to Force H for the Battle of Salerno in mid-1943 and then rejoined the Eastern Fleet in the Indian Ocean at the beginning of 1944.
</item 4>

<item 5>
Type 002 aircraft carrier
The Type 002 aircraft carrier is a second generation Chinese aircraft carrier design.

 The ship will be the first Chinese aircraft carrier to be equipped with a catapult.

 According to the latest report, the construction of this carrier has been rescheduled for a decision on the catapults, where the latest competition results
suggested that steam catapults will be used in the Type 002 aircraft carrier.

 The addition of aircraft catapult will give China the ability to launch various fixed wing support aircraft like airborne early warning (AEW) and carrier
onboard delivery aircraft.

 Fighters can also be launched at full combat load and reach its full potential unlike current Type 001 aircraft carriers operated by Chinese navy.
</item 5>

<item 6>
VAQ-135
Electronic Attack Squadron 135 (VAQ-135), known as the "Black Ravens", is a United States Navy electronic attack squadron that currently operates the EA-18G
Growler carrier-based electronic warfare jet aircraft.

 The squadron is permanently stationed at Naval Air Station Whidbey Island with a radio callsign of ""Thunder"".
</item 6>

<item 7>
Goliath (Rosyth)
Goliath is a crane in Rosyth Dockyard, Scotland, with a lift capacity of 1000 t , the largest in Britain.
</item 7>

<item 8>
RAAF Base Amberley
RAAF Base Amberley (ICAO: YAMB) is a Royal Australian Air Force (RAAF) military airbase located 8 km southwest of Ipswich, Queensland in Australia and 50 km
southwest of Brisbane.

 It is currently home to No. 1 Squadron and No. 6 Squadron (operating the F/A-18F Super Hornet), No. 33 Squadron (taking delivery of the Airbus KC-30A) and No.
36 Squadron (operating the Boeing C-17 Globemaster III jet transport).

 Amberley is also home to Army units making up the 9th Force Support Battalion (9FSB).

 Located on 1600 ha , RAAF Amberley is the largest operational base in the RAAF, employing over 5,000 uniformed and civilian personnel.

 There are a variety of other formations on the base such as training colleges and maintenance areas.

 Amberley's largest squadron in terms of personnel is No. 382 Expeditionary Combat Support Squadron RAAF (ECSS) providing both garrison and deployed combat
support.
</item 8>

<item 9>
HMS Prince of Wales (R09)
HMS "Prince of Wales" is the second "Queen Elizabeth"-class aircraft carrier under construction for the Royal Navy, with plans for active service from 2020.

 She is the seventh Royal Navy ship to have the name HMS "Prince of Wales".

 Construction of the ship began in 2011 at Rosyth Dockyard and in April 2016, was said to be around 80% structurally complete.
</item 9>

<item 10>
Portsmouth Naval Memorial
The Portsmouth Naval Memorial, sometimes known as Southsea Naval Memorial, is a war memorial in Portsmouth, Hampshire, England, on Southsea Common beside
Clarence Esplanade, between Clarence Pier and Southsea Castle.

 The memorial commemorates approximately 25,000 British and Commonwealth sailors who were lost in the World Wars, around 10,000 sailors in the First World War
and 15,000 in the Second World War.

 The memorial features a central obelisk, with names of the dead on bronze plaques arranged around the memorial according to the year of death.
</item 10>

<item 11>
HMS Monmouth
Seven ships of the Royal Navy have been named HMS "Monmouth".

 Monmouth was the name of a castle and is now the name of a town in Wales; the name also recognises James Scott, 1st Duke of Monmouth, the "Black Duke".

 The first HMS "Monmouth" was named after the town but whilst the second one was being used the Monmouth Rebellion took place and this caused some concern to
the crew.

 Since that time, all of "Monmouth"s have had their names painted in black and the name and the crest are covered because of the shame of the Duke of Monmouth's
execution.

 Today the officers of the latest HMS "Monmouth" carry black handkerchiefs and the ship is known as the Black Duke.

 However the town of Monmouth still gives the freedom of the town to the ship's crew and talks of the "enduring link" between the town and the ship.
</item 11>

<item 12>
HMS Queen Elizabeth March
"HMS Queen Elizabeth March", composed by WO2 bandmaster John Morrish RM, was the winning composition for the 2012 Royal Marines Band Service March Competition,
sponsored by the Aircraft Carrier Alliance.

 The march was written for the first of the new generation, of Royal Navy Queen Elizabeth-class aircraft carriers.
</item 12>

<item 13>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 13>

<item 14>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 14>

<item 15>
List of sunken aircraft carriers
With the advent of heavier-than-air flight, the aircraft carrier has become a decisive weapon at sea.

 In 1911 aircraft began to be successfully launched and landed on ships with the successful flight of a Curtiss Pusher aboard the USS "Pennsylvania".

 The British Royal Navy pioneered the first aircraft carrier as floatplanes, as flying boats under performed compared to traditional land based aircraft.

 The first true aircraft carrier was the HMS "Argus" , launched in late 1917 with a complement of 20 aircraft, a flight deck of 550 ft and 68 ft wide.

 The last aircraft carrier sunk in wartime was the Japanese carrier "Amagi", in Kure Harbour in July 1945.

 The greatest loss of life was the 2,046 killed on the "Akitsu Maru"—a converted passenger liner with a small flight deck, carrying the Imperial Japanese Army's
64th Infantry Regiment.
</item 15>

<item 16>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 16>

<item 17>
Rosyth railway station
Rosyth railway station serves the town of Rosyth in Fife, Scotland.

 The station is managed by Abellio ScotRail and lies on the Fife Circle Line, 23.6 km north of Edinburgh Waverley .

 It was opened in 1917 by the North British Railway (as "Rosyth Halt") to serve the nearby naval dockyard.
</item 17>

<item 18>
DFDS
DFDS is Northern Europe's largest shipping and logistics company.

 The company's name is an abbreviation of Det Forenede Dampskibs-Selskab (literally "The United Steamship Company").

 DFDS was founded in 1866, when C.F. Tietgen merged the three biggest Danish steamship companies of that day.
</item 18>

<item 19>
Boeing F/A-18E/F Super Hornet
The Boeing F/A-18E and F/A-18F Super Hornet are twin-engine carrier-capable multirole fighter aircraft variants based on the McDonnell Douglas F/A-18 Hornet.

 The F/A-18E single-seat and F/A-18F tandem-seat variants are larger and more advanced derivatives of the F/A-18C and D Hornet.

 The Super Hornet has an internal 20 mm M61 rotary cannon and can carry air-to-air missiles and air-to-surface weapons.

 Additional fuel can be carried in up to five external fuel tanks and the aircraft can be configured as an airborne tanker by adding an external air refueling
system.
</item 19>

<item 20>
City Cruises
City Cruises is a public limited company that operates scheduled public sightseeing cruises on the River Thames in London, serving Westminster, London Eye,
Tower and Greenwich piers every day throughout the year.

 It operates the services mainly using purpose-built wheelchair-accessible 'RiverLiner' vessels, which have a large open top deck and enclosed lower saloon with
panoramic windows and bars, backed up by some ex-Paris single-deck conservatory-style sightseeing boats.

 The company also owns a number of other boats with which it provides a variety of private charter and waterage services on the River Thames.

 City Cruises owns the London Showboat brand, under which it operates an evening dinner, cabaret and dance cruise from Westminster Pier throughout the year, and
also owns and operates the Restaurant Ship Hispaniola, which is permanently moored alongside Victoria Embankment close to Embankment Underground station in
central London.
</item 20>
=== END ITEM id=6872e85ab0e76fdb ===

=== ITEM id=097e8d2596bc5370 ===
Gold sentences and facts:
Sentence 0: Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A ' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B ' and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark .
  Fact 0.0: All subjects are taken on the same level, and there is no higher or standard grade as in the past.
  Fact 0.1: There are three pass levels, each with different pass requirements.
  Fact 0.2: The first pass level is a pass with Higher certificate.
  Fact 0.3: To pass with Higher certificate, a learner must obtain 40% in home language, 40% in two other subjects, and 30% in three other subjects.
  Fact 0.4: A learner who passed matric with Higher certificate level cannot enroll for a University Degree.
  Fact 0.5: A learner who passed matric with Higher certificate level cannot enroll for a Diploma at an institute of higher learning.
  Fact 0.6: The mean mark in any subject is usually about 55.
  Fact 0.7: Only a small proportion of candidates score an 'A' in any subject, from as little as 2% to a maximum of about 10% in subjects taken by highly select groups.
  Fact 0.8: A further 8 to 15% of candidates are likely to gain a 'B' in a subject.
  Fact 0.9: About 20 to 25% of candidates achieve a 'C' grade.
  Fact 0.10: The National Senior Certificate is a group certificate.
  Fact 0.11: The National Senior Certificate records an aggregate mark.

Retrieved items:
<item 1>
Bachelor's degree
Honours degrees in Nigeria are differentiated only on the basis of performance . Honours degrees include the first - class degree , second - class degrees (
upper and lower ) and the third - class degree , but not the pass . All university students must do an independent research project which applies the knowledge
obtained during the previous years of study . The project work must be submitted in the semester before graduation and usually takes a significant number of
points . Further course work is not precluded during the project work , but the courses are fewer and are at an advanced level . Project work is orally defended
before the faculty and before peers . In the sciences and engineering a demonstration of the project is usually required . The exceptions are theoretical work ,
for which a media project is required . South Africa ( edit ) In South Africa , an honours degree is an additional postgraduate qualification in the same area
as the undergraduate major , and requires at least one further year of study as well as a research report .
</item 1>

<item 2>
National Senior Certificate
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens . Assessment ( edit ) There are three types of
subjects : General Subjects An end - of - year examination : 75 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical
Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Practical component : 25 % of the
total mark Language Subjects An end - of - year examination : 50 % of the total mark Portfolio ( Continuous Assessment ) : 25 % of the total mark Oral
Examination : 25 % of the total mark Continuous Assessment ( CASS ) includes all the tests , examinations , tasks , activities , orals and projects done
throughout the year . Matric results are usually out of 400 marks .
</item 2>

<item 3>
National Senior Certificate
V Group a : fundamentals ( compulsory ) ( edit ) Learners must study 4 compulsory subjects , Two official languages of South Africa must be studied : Afrikaans
English Ndebele Northern Sotho Sesotho Siswati Tsonga Tswana Venda Xhosa Zulu Mathematics or Mathematical Literacy Life Orientation Group B : electives ( edit )
At least 3 subjects from the following : Accounting Agricultural Management Practices Agricultural Sciences Agricultural Technology Business Studies Civil
Technology Computer Applications Technology ( previously Computer Studies Standard Grade - Literacy ) Consumer Studies Dance Studies Design Dramatic Arts
Economics Electrical Technology Engineering Graphics & Design Geography History Hospitality Studies ( previously Home Economics ) Information Technology (
previously Computer Studies Higher Grade - Programming ) Life Sciences ( previously Biology ) Mechanical Technology Music Physical Science Religion Studies
Second Additional Language Third Additional Language Tourism Visual Arts Life Orientation ( edit ) Life Orientation ( colloquially abbreviated as `` LO '' ) has
been introduced into the senior high school phase as an examination subject . Life Orientation is a broad - learning subject that covers non-academic skills
needed in everyday life .
</item 3>

<item 4>
National Senior Certificate
For example a learner who obtains a mark of zero ( 0 ) out of 300 will obtain 5 % of zero ( which is zero ) for language compensation ; a learner who obtains 10
out of 300 will receive 5 % of 10 , which is 0 , 5 marks , for language compensation ; a learner who obtains 100 out of 300 marks will obtain an additional 5
marks for language compensation . '' This kind of compensation has some impact on pass rates , but does provide significant impact at the upper end of the scale
, affecting those applying for admission to university . For example , a qualifying learner obtaining 95 % would receive 95 x 1.05 = 99.75 % ( which rounds to
100 % ) . A learner obtaining 40 % would receive 40 x 1.05 = 42.0 % . University entrance ( edit ) In addition to minimum grades required in each subject ,
universities either set their own entrance tests and / or use the National Benchmark Tests ( NBT ) .
</item 4>

<item 5>
National Senior Certificate
: 10 - 2007 ) Jump up ^ Politicsweb , 3 January 2011 , `` Umalusi explains matric mark adjustments '' , Dr Sizwe Mabizela , 03 January 2011 Jump up ^
http://nbt.ac.za/ About NBT Retrieved 21 March 2011 Jump up ^ http://wced.pgwc.gov.za/circulars/circulars08/e33_08.html External links ( edit ) Department of
Education official site IEB official site Retrieved from `` https://en.wikipedia.org/w/index.php?title=National_Senior_Certificate&oldid=837110357 '' Categories
: Education in South Africa Secondary school qualifications Hidden categories : Articles needing additional references from April 2010 All articles needing
additional references Talk Contents About Wikipedia Add links This page was last edited on 18 April 2018 , at 19 : 39 . About Wikipedia
</item 5>

<item 6>
Bar examination
Part A of the Bar Examinations are administered by SILE as well . All foreign university graduates are also required to complete an additional six - month
training known as the Relevant Legal Training , to prove practical competence with a local law firm , or practice . Both the Relevant Legal Training , and the
Singapore Bar Examinations ( Part A ) must be completed by a candidate before said candidate is allowed to commence either their Practice Training Contract , or
sit for the Singapore Bar Examinations ( Part B) . South Africa ( edit ) See Legal education : South Africa . Thailand ( edit ) In Thailand , the bar
examination is different from the lawyer licence . To practice law as a lawyer , i.e. to speak in the court , one must pass a lawyer licence examination and
does not need to be called to the bar . People take the bar examination to become qualified to take a judge or public prosecutor examination . To be called to
the bar , one must pass the written exams consisting of four parts as follows . Civil and commercial law , intellectual property law , and international trade
law . Criminal law , employment law , constitution law , administrative law , and tax law .
</item 6>

<item 7>
Bar examination
Criminal law , employment law , constitution law , administrative law , and tax law . Civil procedure law , bankruptcy and business reorganization law , and the
system of the court of justice . And Criminal procedure law , human rights , and law on the evidence . Each part has 10 essay questions . The pass mark is 50 .
The parts 1 - 2 are usually taken in October and the rest are usually taken in March . One does not need to pass all four parts in one year . After passing all
the written exams , there is an oral exam . Around 10,000 bar students sit the exam each year . In 2013 , 1,231 students were called to the bar , 111 of whom
did it in only one year . Quite confusingly with international norms , students called to the bar are referred to as netibandit ( เนติบัณฑิต ) , which gets
translated into English as Barrister - at - Law . The Thai legal profession , however , is a fused one and those with lawyer licenses are able to practice both
as barristers and solicitors in the British / Commonwealth sense .
</item 7>

<item 8>
Bar examination
To be called to the Singaporean Bar , all law graduates must complete the following : Sit for , and pass the Singapore Bar Examinations ( Part B) . Completed a
six - month training contract known as the Practice Training Contract with a local law firm , or practice . Subject to an order from Court , legal trainees who
have completed at least three months of their Practice Training Contract , as well as sat for and passed the Singapore Bar Examinations ( Part B ) , are able to
seek partial admission to the Bar . By applying to the Court to be part - called , candidates are granted the right to appear before the Court in specific
circumstances . In addition , all law graduates of non-Singaporean university must complete the following additional requirements : Sit for , and pass the
Singapore Bar Examinations ( Part A ) . The five subjects which are offered in this exam are , Administrative and Constitutional Law , Company Law , Criminal
Law , Evidence , and Land Law . All foreign university graduates are required to pass this exam to prove competence in Singaporean law . Part A of the Bar
Examinations are administered by SILE as well .
</item 8>

<item 9>
Bachelor's degree
, M.Sc. and Ph. D . ) , but other classes may be required for an additional postgraduate diploma before such eligibility . Furthermore , all graduating students
are obliged to do the National Youth Service Corps ( NYSC ) requirement , which usually takes one year , after which they are eligible to pursue higher degrees
. The NYSC is a paramilitary service that involves students ' being posted to different parts of the country to serve in various capacities . Principal
objectives of the NYSC are to forge national cohesion , encourage students to apply their obtained knowledge to solving problems of rural Nigeria , and others .
The NYSC was established by law after the Nigerian Civil War . Polytechnical schools ( polytechnics ) in Nigeria are not considered universities . They are
mandated to educate technicians of high calibre ; they offer the OND ( ordinary national diploma ) and the HND ( higher national diploma ) . The polytechnics
focus very strongly on practical technical training . The B.Sc. and HND are compared in engineering circles but there are significant differences in training
philosophies . Honours degrees in Nigeria are differentiated only on the basis of performance .
</item 9>

<item 10>
Bachelor's degree
Colombia ( edit ) In Colombia , secondary school has two milestones , in 9th and 11th grades . After completing the first 4 years of secondary school ( 6th ,
7th , 8th and 9th grades ) , a student is considered to have completed the basic secondary school while after completed the last two years ( 10th and 11th
grades ) is considered to have completed `` bachillerato '' or high school diploma . This degree can be only academic ( the most common ) or : military , given
by military specialised schools and gives the opportunity for male students not to go to obligatory military service . commercial , which grants students
focussed skills on accountancy . technical , which grants students focussed skills on technical abilities such in electricity , mechanics and related matters .
Academic , which grants students focussed skills on elementary education . After graduating from high - school , hopeful students must present a nationwide exam
that determines their eligibility to apply for their desired program , depending on the score the student achieves on the exam . In Colombia , the system of
academic degrees is similar to the US model .
</item 10>

<item 11>
Bar examination
This exam is composed of three parts : Criminal Law , Criminal Procedural Law and Law of Criminal Enforcement Civil Law , Civil Procedural Law and Business Law
Constitutional Law , Administrative Law , Labor Law , Social Security Law and Law of the European Union . After passing these exams the candidate can practice
law as an attorney - at - law / barrister or as a secretary / judge at the court or as a prosecutor at the public prosecutor 's office or in - house legal
counsel or may operate individually at any field of law . Ireland ( edit ) The bar exams in Ireland are the preserve of the Honorable Society of King 's Inns ,
which runs a series of fourteen exams over ten weeks , from March to June each year , for those enrolled as students in its one - year Barrister - at - Law
degree course . These exams cover such skills as advocacy , research and opinion writing , consulting with clients , negotiation , drafting of legal documents
and knowledge of civil and criminal procedure . For those who fail to meet the requisite 50 % pass mark , repeats are held in the following August and September
.
</item 11>

<item 12>
National Senior Certificate
The IEB operates on a national level catering primarily for independent schools . Contents ( hide ) 1 Subject requirements 1.1 Group A : Fundamentals (
Compulsory ) 1.2 Group B : Electives 2 Life Orientation 3 Assessment 4 Level system ( 1 to 7 ) 5 The 5 % language compensation 6 University entrance 7 See also
8 References 9 External links Subject requirements. ( edit ) Learners study at least 7 subjects - 4 compulsory and at least 3 electives . All subjects are
written on one grade only and are no longer written on Higher or Standard Grade . Not all schools offer the full range of Elective subjects listed here . Each
school may offer subjects specific to its academic orientation . For example , Agriculture Schools offer the agriculture - orientated subjects whereas technical
Schools offer the practical and mechanical - orientated subjects.
</item 12>

<item 13>
National Senior Certificate
There are three pass levels , each with different pass requirements. First is a pass with Higher certificate , one must obtain 40 % in home language , 40 % in
two other subjects and must obtain 30 % in three other subjects . A learner who passed matric with higher certificate level , can not enroll for a University
Degree nor a Diploma at an institute of higher learning . The mean mark in any subject is usually about 55 . Only a small proportion of candidates score an ' A
' in any subject ( from as little as 2 % to a maximum of about 10 % in subjects taken by highly select groups . ) A further 8 -- 15 % are likely to gain a ' B '
and about 20 -- 25 % achieve a ' C ' grade . The National Senior Certificate is a group certificate and records an aggregate mark . The Department of Basic
Education has responsibility for general educational policy to be implemented by nine provincial education departments and private providers such as the
Independent Examinations Board ( IEB ) . There are nine provincial examination boards and three independent boards , of which the IEB is the biggest . The IEB
operates on a national level catering primarily for independent schools .
</item 13>

<item 14>
National Senior Certificate
To study for a bachelor 's degree at a South African university requires that the applicant has at least an NSC endorsed by Umalusi , with a pass of 30 % in the
chosen university 's language of learning and teaching , as well as a level 4 or higher in the following list of designated , 19 - credit subjects : Accounting
Agricultural Sciences Business Studies Dramatic Arts Economics Engineering Graphics and Design Geography History Consumer Studies Information Technology
Languages ( one language of learning and teaching at a higher education institution and two other recognised language subjects ) Life Sciences Mathematics
Mathematical Literacy Music Physical Sciences Religion Studies Visual Arts See also ( edit ) High school # South Africa Matriculation in South Africa
Independent Examinations Board References ( edit ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : QUESTION 757 , DATE OF PUBLICATION OF INTERNAL QUESTION PAPER :
11 / 03 / 2011 ( INTERNAL QUESTION PAPER : 06 / 2011 ) Jump up ^ SOUTH AFRICAN NATIONAL ASSEMBLY : WRITTEN REPLY TO QUESTION 469 , DATE OF PUBLICATION IN
INTERNAL QUESTION PAPER : 26 - 03 - 2007 ( INTERNAL QUESTION PAPER NO.
</item 14>

<item 15>
Bachelor's degree
Honours degrees normally require 360 credits with a minimum of 90 at level 6 , while ordinary degrees need 300 credits with s minimum of 60 at level 6 .
Bachelor 's degrees in medicine , dentistry and veterinary science are at level 7 , with learning spanning levels 4 to 7 , and are not normally credit rated .
The Diploma of Higher Education is a level 5 ( second year of bachelor 's degree ) qualification and requires 240 credits , a minimum of 90 at level 5 ; The
Certificate of Higher Education is a level 4 ( first year of bachelor 's degree ) qualification and requires 120 credits , a minimum of 90 at level 4 . Other
qualifications at level 6 of the Framework for Higher Education Qualifications or the Regulated Qualifications Framework , such as graduate diplomas and
certificates , some BTEC Advanced Professional awards , diplomas and certificates , and the graduateship of the City & Guilds of London Institute are at the
same level as bachelor 's degrees , although not necessarily representing the same credit volume .
</item 15>

<item 16>
National Senior Certificate
Life Orientation is a broad - learning subject that covers non-academic skills needed in everyday life . Life Orientation is examined , marked and moderated
internally and comprises the following sections : World of Work , helping learners find guidance in their choice of career and prepare them for the working
world Health Education , this sections includes sex education , HIV / Aids talks , pregnancy , etc . Physical Education , involves physical exercise and
training , it is done on a separate basis but eventually forms part of the Life Orientation mark Religious Education , each South African school decides which
religion to adhere to ( as according to the South African schools act ) , learners may be exempted from these classes . In practice this means that learners may
be exempted from , example , the Bible Studies class , but are compelled to attend the Religious Studies class ( which deals with all religions as a study ) .
Citizenship and Responsibility , this section teaches learners about their rights and their duties as citizens .
</item 16>

<item 17>
Bachelor's degree
In cases of poor performance , the time limit is double the standard amount of time . For example , one may not study for more than 10 years for a five - year
course . Students are normally asked to leave if they must take longer . Nigerian universities offer B.Sc. , B. Tech. ( usually from Universities of Technology
) , B. Arch . ( six years ) , and other specialized undergraduate degrees , such as B. Eng . Science undergraduate degrees may require six months or a semester
dedicated to SIWES ( Students Industrial Work Experience Scheme ) but it is usually mandatory for all engineering degrees . A semester for project work / thesis
is required , not excluding course work , during the bachelor thesis in the final year . The classifications of degrees : first - class , second - class ( upper
and lower ) , third - class ( with honours ; i.e. , B.Sc . ( Hons ) ) and a pass ( no honours ) . First - and second - class graduates are immediately eligible
for advanced postgraduate degrees ( i.e. , M.Sc. and Ph. D . )
</item 17>

<item 18>
National Senior Certificate
( Written reply to parliamentary question in 2011 ) `` The compensation applies to learners whose first language is neither English nor Afrikaans and who offer
an African language as their first language . They receive an additional 5 % on their non-language subjects . The measure was first introduced in 1999 by the
South African Certification Council . '' ( Written reply to parliamentary question in 2007 , ) Dr Sizwe Mabizela , Chairperson of Council , Umalusi has provided
further explanation : `` This is the most misunderstood concept in this country . In terms of the policy on language compensation , learners who offer an
African language as Home Language and do not offer Afrikaans or English as Home language qualify for a 5 % language compensation on the mark they have obtained
in a non-language subject .
</item 18>

<item 19>
National Senior Certificate
Matric results are usually out of 400 marks . Level system ( 1 to 7 ) ( edit ) Level 7 : 80 - 100 % ( Outstanding achievement ) Level 6 : 70 - 79 % (
Meritorious achievement ) Level 5 : 60 - 69 % ( Substantial achievement ) Level 4 : 50 - 59 % ( Moderate achievement ) Level 3 : 40 - 49 % ( Adequate
achievement ) Level 2 : 30 - 39 % ( Elementary achievement ) Level 1 : 0 - 29 % ( Not achieved - Fail ) The 5 % language compensation ( edit ) Language
compensation is described by several sources : `` To the final mark is added the language compensation , which is 5 % of the mark attained by the candidate for
all non-language subjects , for candidates whose mother tongue is not English or Afrikaans . The 5 % compensates learners for the disadvantage suffered by these
candidates being instructed in a language that is not their mother tongue . ''
</item 19>

<item 20>
National Senior Certificate
National Senior certificate - wikipedia National Senior certificate Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( April 2010 ) ( Learn how and
when to remove this template message ) The National Senior Certificate or NSC is a high school diploma and is the main school - leaving certificate in South
Africa . This certificate is commonly known as the matriculation ( matric ) certificate , as grade 12 is the matriculation grade . The NSC , previously known as
the Further Education and Training Certificate or FETC , replaced the Senior Certificate with effect from 2008 and was phased in starting with grade 10 in 2006
. Pupils study at least seven subjects , including two compulsory official South African languages , either Mathematics or Mathematical Literacy , Life
Orientation and three elective subjects . Subjects are all taken on the same level - there is no higher or standard grade as in the past . There are three pass
levels , each with different pass requirements.
</item 20>
=== END ITEM id=097e8d2596bc5370 ===

=== ITEM id=bf0355b479b7e9fe ===
Gold sentences and facts:
Sentence 0: A noteworthy example of a trabeated system is in Volubilis , from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched style .
  Fact 0.0: A noteworthy example of a trabeated system is in Volubilis.
  Fact 0.1: The Volubilis trabeated example is from the Roman era.
  Fact 0.2: In Volubilis, one side of the Decumanus Maximus is lined with trabeated elements.
  Fact 0.3: In Volubilis, the opposite side of the roadway is designed in arched style.

Retrieved items:
<item 1>
Romanesque art
Of all the many examples that occur on Romanesque portals , one of the most outstanding is that of the central figure of Christ at La Madeleine , Vezelay .
Another influence from Insular art are engaged and entwined animals , often used to superb effect in capitals ( as at Silos ) and sometimes on a column itself (
as at Moissac ) . Much of the treatment of paired , confronted and entwined animals in Romanesque decoration has similar Insular origins , as do animals whose
bodies tail into purely decorative shapes . ( Despite the adoption of Hiberno - Saxon traditions into Romanesque styles in England and on the continent , the
influence was primarily one - way . Irish art during this period remained isolated , developing a unique amalgam of native Irish and Viking styles which would
be slowly extinguished and replaced by mainstream Romanesque style in the early 13th century following the Anglo - Norman invasion of Ireland . ) Judas Iscariot
hangs himself , assisted by devils , always a favourite subject of carvers . Autun Cathedral Subject matter ( edit ) Most Romanesque sculpture is pictorial and
biblical in subject .
</item 1>

<item 2>
Bed
A mortise or slot is cut vertically in the bedpost . Pins are inserted horizontally in the bed post so that the pins perpendicularly intersect the mortise . For
example , if one looked in the mortise , one might see part of one horizontal pin at the bottom of the mortise and a part of a second pin toward the top of the
mortise . Hooks are installed at the end of the rail . Usually these hooks are part of a plate that is attached to the rail . The hooks then are inserted into
the bed post mortise and hook over the pins . Plate - and - hook fastener . Instead of pins inserted horizontally into the bedpost , an eye plate ( post plate )
is installed on the bedpost . The hooks are installed on the rail , either as surface mount or recessed . Depending on the hardware , the bedpost may require a
mortise in order to allow the hooks to fasten to the plate . This is also referred to as a keyhole fastener , especially if the connector is more of a `` plug
'' than a `` hook '' . Bed bolts ( `` through - bolts '' ) are a different means of a knock - down connection .
</item 2>

<item 3>
Post and lintel
See also ( edit ) Wikimedia Commons has media related to Post and Beam and Lintels . Architrave - structural lintel or beam resting on columns - pillars
Atalburu - Basque decorative lintel Dolmen - Neolithic megalithic tombs with structural stone lintels Dougong - traditional Chinese structural element I - beam
- steel lintels and beams Marriage stone - decorative lintel Timber framing - post and beam systems Structural design Opus caementicium Notes ( edit ) Jump up ^
Post and lintel is the main structural system in Northern China , the southern traditional timber buildings which use a column - and - tie structural system .
`` Structural Mechanism Of Southern Chinese Traditional Timber Frame Buildings '' SCIENCE CHINA Technological Sciences. 2011 , Vol 54 ( 7 )
http://www.redorbit.com/news/science/1112427956/structural-mechanism-of-southern-chinese-traditional-timber-frame-buildings/ Jump up ^ Summerson , 13 - 14 Jump
up ^ Summerson , 19 - 21 Jump up ^ C. Michael Hogan , Volubilis , Megalithic Portal , ed .
</item 3>

<item 4>
Post and lintel
The trabeated system is a fundamental principle of Neolithic architecture , Ancient Indian architecture , Ancient Greek architecture and Ancient Egyptian
architecture . Other trabeated styles are the Persian , Lycian , Japanese , traditional Chinese , and ancient Chinese architecture , especially in northern
China , and nearly all the Indian styles . The traditions are represented in North and Central America by Mayan architecture , and in South America by Inca
architecture . In all or most of these traditions , certainly in Greece and India , the earliest versions developed using wood , which were later translated
into stone for larger and grander buildings . Timber framing , also using trusses , remains common for smaller buildings such as houses to the modern day . The
biggest disadvantage to a post and lintel construction is the limited weight that can be held up , and the small distances required between the posts . Ancient
Roman architecture 's development of the arch allowed for much larger structures to be constructed . The arcuated system spreads larger loads more effectively ,
and replaced the post and lintel trabeated system in most larger buildings and structures , until the introduction of steel girder beams in the industrial era .
</item 4>

<item 5>
Post and lintel
Engineering ( edit ) Post and lintel construction is one of four ancient structural methods of building , the others being the corbel , arch - and - vault , and
truss . There are two main force vectors acting upon the post and lintel system : weight carrying compression at the joint between lintel and post , and tension
induced by deformation of self - weight and the load above between the posts . The two posts are under compression from the weight of the lintel ( or beam )
above . The lintel will deform by sagging in the middle because the underside is under tension and the topside is under compression . See also ( edit )
Wikimedia Commons has media related to Post and Beam and Lintels .
</item 5>

<item 6>
Florence Cathedral
The rails were connected end - to - end with lead - glazed iron splices . The cross ties and rails were notched together and then covered with the bricks and
mortar of the inner dome . The cross ties of the bottom chain can be seen protruding from the drum at the base of the dome . The others are hidden . Each stone
chain was supposed to be reinforced with a standard iron chain made of interlocking links , but a magnetic survey conducted in the 1970s failed to detect any
evidence of iron chains , which if they exist are deeply embedded in the thick masonry walls . Brunelleschi also included vertical `` ribs '' set on the corners
of the octagon , curving towards the center point . The Ribs , 13 feet ( 4 meters ) deep , are supported by 16 concealed ribs radiating from center . The ribs
had slits to take beams that supported platforms , thus allowing the work to progress upward without the need for scaffolding . A circular masonry dome can be
built without supports , called centering , because each course of bricks is a horizontal arch that resists compression .
</item 6>

<item 7>
Post and lintel
As with the Roman temple portico front and its descendents in later classical architecture , trabeated features were often retained in parts of buildings as an
aesthetic choice . The classical orders of Greek origin were in particular retained in buildings designed to impress , even though they usually had little or no
structural role . Contents ( hide ) 1 Lintel beams 2 Engineering 3 See also 4 Notes 5 References Lintel beams ( edit ) Further information : Beam ( structure )
In architecture , a post-and - lintel or trabeated system refers to the use of horizontal beams or lintels which are borne up by columns or posts . The name is
from the Latin trabs , beam ; influenced by trabeatus , clothed in the trabea , a ritual garment . A noteworthy example of a trabeated system is in Volubilis ,
from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched
style . In India the style was used originally for wooden construction , but later the technique was adopted for stone structures for decorated load - bearing
and purely ornamented non-structural purposes .
</item 7>

<item 8>
Romanesque art
The Gloucester candlestick , early 12th century The bronze Gloucester candlestick and the brass font of 1108 -- 17 now in Liège are superb examples , very
different in style , of metal casting . The former is highly intricate and energetic , drawing on manuscript painting , while the font shows the Mosan style at
its most classical and majestic . The bronze doors , a triumphal column and other fittings at Hildesheim Cathedral , the Gniezno Doors , and the doors of the
Basilica di San Zeno in Verona are other substantial survivals . The aquamanile , a container for water to wash with , appears to have been introduced to Europe
in the 11th century . Artisans often gave the pieces fantastic zoomorphic forms ; surviving examples are mostly in brass . Many wax impressions from impressive
seals survive on charters and documents , although Romanesque coins are generally not of great aesthetic interest . The Cloisters Cross is an unusually large
ivory crucifix , with complex carving including many figures of prophets and others , which has been attributed to one of the relatively few artists whose name
is known , Master Hugo , who also illuminated manuscripts .
</item 8>

<item 9>
Post and lintel
Post and lintel - wikipedia Post and lintel Jump to : navigation , search Post and lintel construction of the World Heritage Monument site Airavatesvara Temple
, India Leinster House in Dublin retains columns under a pediment for aesthetic reasons ; the similar façade at the White House at least holds up a porch Timber
frame of a modern building under construction , also using trusses Stonehenge , an example of Neolithic architecture post and lintel construction . In
architecture , post and lintel ( also called prop and lintel or a trabeated system ) is a building system where strong horizontal elements are held up by strong
vertical elements with large spaces between them . This is usually used to hold up a roof , creating a largely open space beneath , for whatever use the
building is designed for . The horizontal elements are called by a variety of names including lintel , header , architrave or beam , and the supporting vertical
elements may be called columns , pillars , or posts . The use of wider elements at the top of the post , called capitals , to help spread the load , is common
to many traditions .
</item 9>

<item 10>
Post and lintel
A. Burnham ( 2007 ) Jump up ^ L. Sprague De Camp , Ancient Engineers : Technology & Invention from the Earliest Times to the Renaissance ( U.S.A. : Barnes and
Noble , 1993 edition ) , 35 . References ( edit ) Summerson , John , The Classical Language of Architecture , 1980 edition , Thames and Hudson World of Art
series , ISBN 0500201773 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Post_and_lintel&oldid=787548858 '' Categories : Architectural elements
Ancient Roman architectural elements Building Construction terminology Doors Windows Timber framing Structural system Talk Contents About Wikipedia فارسی
Gaeilge Edit links This page was last edited on 26 June 2017 , at 00 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ;
additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia
Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>
=== END ITEM id=bf0355b479b7e9fe ===
