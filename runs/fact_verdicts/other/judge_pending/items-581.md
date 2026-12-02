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

This file has 5 items.

=== ITEM id=0682efc2b005eb54 ===
Gold sentences and facts:
Sentence 0:  After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.
  Fact 0.0: He spent some time in general practice.
  Fact 0.1: He became a Lecturer in animal behaviour at De Montfort University.
  Fact 0.2: He became a Senior Lecturer in animal behaviour at De Montfort University.
  Fact 0.3: He became a Principal Lecturer in animal behaviour at De Montfort University.
  Fact 0.4: He subsequently moved to the University of Lincoln.
  Fact 0.5: He has been Head of the Department of Biological Sciences at the University of Lincoln.
Sentence 1:  Individuals who have earned a Doctor of Philosophy degree may, in most jurisdictions, use the title of "Doctor" (often abbreviated "Dr") or, in non-English speaking countries, variants such as "Dr. phil."
  Fact 1.0: People who have earned a Doctor of Philosophy degree may, in most jurisdictions, use the title 'Doctor'.
  Fact 1.1: The title 'Doctor' is often abbreviated 'Dr'.
  Fact 1.2: In non-English speaking countries, people with a Doctor of Philosophy degree may use variants such as 'Dr. phil.'

Retrieved items:
<item 1>
Steven K. Galson
Steven Kenneth Galson (born 1956) is an American public health physician.

 He is currently Senior Vice President for Global Regulatory Affairs at Amgen, the S. California-based innovative global biopharmaceutical company.

 He is also Professor-at-Large at the Keck Graduate Institute for Applied Life Sciences in Clarmont, California.

 He is a retired rear admiral in the United States Public Health Service Commissioned Corps and public health administrator who served as the acting Surgeon
General of the United States from October 1, 2007 – October 1, 2009.

 He served concurrently as acting Assistant Secretary for Health from January 22, 2009 to June 25, 2009, and as the Deputy Director and Director of the Center
for Drug Evaluation and Research (CDER) at the Food and Drug Administration from 2001 to 2007.

 As the Acting Surgeon General, he was the commander of the United States Public Health Service Commissioned Corps and, while serving as the Assistant Secretary
for Health, was the operational head of the Public Health Service.
</item 1>

<item 2>
Antje Boetius
Antje Boetius (born 5 March 1967) is a German marine biologist presently serving as professor of geomicrobiology at the Max Planck Institute for Marine
Microbiology, University of Bremen.

 She received the Gottfried Wilhelm Leibniz Prize, with 2.5 million euros in funding, in March 2009 for her study of sea bed microorganisms that affect the
global climate.

 She was the first person to describe anaerobic oxidation of methane, and believes the Earth's earliest life forms may have subsisted on methane in the absence
of molecular oxygen (instead reducing oxygen-containing compounds such as nitrate or sulfate).

 She has also suggested such life forms may be able to reduce the rate of climate change in future.
</item 2>

<item 3>
Wale Adebanwi
Professor Wale Adebanwi, (born 1969), is a Nigerian - born first Black African Rhodes Professor at Oxford University
</item 3>

<item 4>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 4>

<item 5>
Dean of Chelmsford
The Dean of Chelmsford is the head ("primus inter pares" – first among equals) and chair of the Cathedral Chapter, the governing body of Chelmsford Cathedral,
the Cathedral Church of St Mary the Virgin, St Peter and St Cedd.

 Before 2000 the post was designated as a provost, which was then the equivalent of a dean at most English cathedrals.

 The cathedral is the mother church of the Diocese of Chelmsford and seat of the Bishop of Chelmsford.

 The Dean of Chelmsford is also responsible for the Chapel of St Peter-on-the-Wall at Bradwell-on-Sea, founded by St Cedd, among the oldest church buildings in
regular use in England.
</item 5>

<item 6>
Doctor of Philosophy
A Doctor of Philosophy (PhD, Ph.D., or DPhil; Latin "Philosophiae Doctor ") is the highest academic degree awarded by universities in most countries.

 Ph.D.s are awarded for programs across the whole breadth of academic fields.

 The completion of a Ph.D. is often a requirement for employment as a university professor, researcher, or scientist in many fields.

 Individuals who have earned a Doctor of Philosophy degree may, in most jurisdictions, use the title of "Doctor" (often abbreviated "Dr") or, in non-English
speaking countries, variants such as "Dr. phil."

 with their name, and may use post-nominal letters such as "Ph.D.", "PhD" or "DPhil" (depending on the awarding institute).
</item 6>

<item 7>
William McGinnis
William "Bill" McGinnis, Ph.D. is a molecular biologist and professor of biology at the University of California San Diego.

 At UC San Diego he has also served as the Chairman of the Department of Biology from July 1998 - June 1999, as Associate Dean of the Division of Natural
Sciences from July 1, 1999 - June 2000, and as Interim Dean of the newly established Division of Biological Sciences from July 1, 2000 - February 1, 2001.

 Dr. McGinnis was appointed Dean of the Divisional Biological Sciences on July 1, 2013
</item 7>

<item 8>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 8>

<item 9>
Lincoln University College, Malaysia
Lincoln University College, Petaling Jaya, Malaysia, was founded in the year in 2002 as Lincoln College and in 2011 Lincoln College was upgraded to Lincoln
University College.

 Lincoln University College is a private institution that provides higher education, approved by the Malaysian Qualifications Agency (MQA, National
Accreditation Board) and the Ministry of Higher Education.

 Situated in the cosmopolitan town of Petaling Jaya, the university college is close to the capital city, Kuala Lumpur.
</item 9>

<item 10>
Richard F. Wilson
Richard F. Wilson was selected to be Illinois Wesleyan University's 18th President on April 6, 2004 and took office on July 1, 2004.

 He was inaugurated on April 9, 2005.

 He had spent the previous 26 years at the University of Illinois at Urbana-Champaign, leaving as associate chancellor for development and vice president of the
University of Illinois Foundation.

 Mr. Wilson is a Ph.D. graduate of the University of Michigan.

 Wilson announced his intended retirement from Illinois Wesleyan, to take place around June 2015 or whenever a successor is named and transitioned.
</item 10>

<item 11>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 11>

<item 12>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 12>

<item 13>
Ekhard Salje
Ekhard Karl Hermann Salje, FRS (born 1946) is Professor of Mineralogy and Petrology and former Head of the Department of Earth Sciences, Cambridge University.
</item 13>

<item 14>
Umesh Varshney
Umesh Varshney (born 1957) is an Indian molecular biologist, academician and the head of the "Prof.Umesh Varshney's Lab" at the Indian Institute of Science,
Bengaluru.

 He is a J. C. Bose National Fellow of the Department of Science and Technology and is known for his studies on protein synthesis and DNA repair in "Escherichia
coli" and Mycobacterium tuberculosis.

 An elected fellow of the Indian Academy of Sciences, Indian National Science Academy and the National Academy of Sciences (India), he is also a recipient of
the National Bioscience Award for Career Development of the Government of India.

 The Council of Scientific and Industrial Research, the apex agency of the Government of India for scientific research, awarded him the Shanti Swarup Bhatnagar
Prize for Science and Technology, one of the highest Indian science awards, in 2001, and then in 2014 with the G. N. Ramachandran Gold Medal for Excellence in
Biological Sciences & Technology for his contributions to biological sciences.
</item 14>

<item 15>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 15>

<item 16>
David M. Sever
David M. Sever is an American herpetologist, histologist, anatomist and reproductive biologist.

 He has been a professor and department head in the Department of Biological Sciences at Southeastern Louisiana University since 2004, and held the Kenneth
Dyson Endowed Professorship in Biological Sciences from 2012 to 2015.

 He is well known for over 30 years of research on the secondary sexual characteristics of salamanders and more generally on comparative histoanatomy of the
urogenital systems of vertebrates.

 and was recognized as the 2013 Distinguished Herpetologist of the Year by the Herpetologists' League.
</item 16>

<item 17>
Daniel Mills (biologist)
Daniel Simon Mills, FRCVS (born 21 Aug 1966) is an English biologist and the UK's first Professor of Veterinary Behavioural Medicine based at the University of
Lincoln, United Kingdom.

 He attended St Edmund's College, Ware before studying at the University of Bristol where he received his BVSc degree and completed his Ph.D. degree in animal
behaviour from De Montfort University.

 After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and
subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.

 His research has focused on the assessment of emotion in companion animals and the use of semiochemicals to manage their problem behaviour (pheromonatherapy).
</item 17>

<item 18>
Benjamin A. Rogge
Benjamin A. Rogge (June 18, 1920 – November 17, 1980) was an American economist, college administrator, and libertarian writer, speaker and foundation advisor.

 Rogge received an A.B. degree from Hastings College and an M.A. from the University of Nebraska Lincoln.

 Rogge received his PhD in economics from Northwestern.

 At Wabash College, Rogge taught in the summer Institute for Professional Development, in addition to his usual teaching in economics.

 Rogge co-authored an economics principles textbook with John Van Sickle.

 One strength of the text is the account that it gives of Joseph Schumpeter's process of creative destruction.

 Rogge helped organize a series of lectures by Milton Friedman at Wabash that were eventually developed into Friedman's "Capitalism and Freedom" book.

 Much later, Rogge participated in a brainstorming session for Friedman's Free to Choose television series.

 Liberty Fund was founded with money from Pierre Goodrich, who sought advice from Rogge during the Fund's early years.

 Rogge served for many years as a Liberty Fund trustee.
</item 18>

<item 19>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 19>

<item 20>
David Bradley (UK journalist)
David Bradley (born 1966 in England) is a British journalist specializing in science and technology.

 After graduating in 1988 with a degree in Chemistry from Newcastle University, he began his career in technical editing at the Royal Society of Chemistry in
1989 and built up a freelance writing business in his spare time before going full-time freelance in the mid-1990s.

 He has contributed to a wide range of popular science publications, including "Popular Science", "American Scientist", "New Scientist" and "Science".

 As well as numerous newspapers ("The Guardian", "The Daily Telegraph") and trade magazines ("Chemistry in Britain", "Proceedings of the National Academy of
Sciences of the United States of America", "Nature"), and websites (ChemWeb.com, BioMedNet.com, SpectroscopyNOW.com).
</item 20>
=== END ITEM id=0682efc2b005eb54 ===

=== ITEM id=136b388115be4985 ===
Gold sentences and facts:
Sentence 0:  The Park is home to the first flume ride in Ireland (Pirates Plunge).
  Fact 0.0: The Park is home to the first flume ride in Ireland.
  Fact 0.1: The first flume ride in Ireland is named Pirates Plunge.
Sentence 1: Grace O'Malley (c. 1530 – c. 1603; also Gráinne O'Malley, Irish: "Gráinne Ní Mháille" ) was lord of the Ó Máille dynasty in the west of Ireland, following in the footsteps of her father Eoghan Dubhdara Ó Máille.
  Fact 1.0: Grace O'Malley lived from about 1530 to about 1603.
  Fact 1.1: Grace O'Malley is also called Gráinne O'Malley.
  Fact 1.2: Grace O'Malley's Irish name is Gráinne Ní Mháille.
  Fact 1.3: Grace O'Malley was lord of the Ó Máille dynasty in the west of Ireland.
  Fact 1.4: Grace O'Malley followed in the footsteps of her father, Eoghan Dubhdara Ó Máille.

Retrieved items:
<item 1>
Jake and the Never Land Pirates
Jake and the Never Land Pirates (also known as Captain Jake and the Never Land Pirates in the fourth season and associated merchandise) is an Annie
Award-winning musical and interactive American children's animated television series shown on Disney Junior.

 It is based on Disney's "Peter Pan" franchise, which in turn is based on the famous book and play by British author J. M. Barrie.

 It is the first Disney Junior original show following the switch from Playhouse Disney.

 It stars Sean Ryan Fox from "Henry Danger", Megan Richie, Jadon Sand, David Arquette, Corey Burton, Jeff Bennett, Loren Hoskins and Dee Bradley Baker.

 The title character Jake was previously voiced by Colin Ford, and then later by Cameron Boyce, while Izzy was voiced for the first three seasons by Madison
Pettis and Cubby was voiced by Jonathan Morgan Heit.

 The series is created by Disney veteran Bobs Gannaway, whose works include another Disney Junior series, "Mickey Mouse Clubhouse", and films such as "Secret of
the Wings", "The Pirate Fairy" and "".

 The last episode aired on November 6, 2016.
</item 1>

<item 2>
List of Jake and the Never Land Pirates episodes
"Jake and the Never Land Pirates" (also known as "Captain Jake and the Never Land Pirates" in the fourth season and associated merchandise) is an Annie
Award-winning musical and interactive animated television series shown on Disney Junior.

 It is based on Disney's "Peter Pan" franchise, which in turn is based on the famous book and play by British author J.M. Barrie.

 It is the first Disney Junior original show following the switch from Playhouse Disney.

 It stars Sean Ryan Fox from "Henry Danger", Megan Richie, Jadon Sand, David Arquette, Corey Burton, Jeff Bennett, and Loren Hoskins.

 The titular character Captain Jake was previously voiced by Colin Ford, and then later by Cameron Boyce, and finally by Sean Ryan Fox, while Izzy was voiced
for the first three seasons by Madison Pettis and Cubby was voiced by Jonathan Morgan Heit.

 The series is created by Disney veteran Bobs Gannaway, whose works include another Disney Junior series, "Mickey Mouse Clubhouse", and films such as "Secret of
the Wings", "The Pirate Fairy", and "".
</item 2>

<item 3>
Grizzly River Run
Grizzly River Run is located at Disney California Adventure at the Disneyland Resort in Anaheim, California.

 It is similar to Kali River Rapids in Disney's Animal Kingdom but distinctive as the rafts are engineered to spin as they descend chutes.

 The attraction's name comes from Grizzly Peak, the bear shaped mountain that the rapids flow around.

 It was designed by Walt Disney Imagineering and constructed by Intamin.
</item 3>

<item 4>
Pirate Adventure Park
Pirate Adventure Park is a small theme park located beside Westport House in Westport, Ireland.

 The Park is home to the first flume ride in Ireland (Pirates Plunge).

 The Park is Pirate themed due to Wesport House's association with Grace O'Malley.

 The Park was developed by The 11th Marquess of Sligo on the grounds of Westport House.
</item 4>

<item 5>
Christchurch Adventure Park
Christchurch Adventure Park is an Adventure park in the Port Hills of Christchurch, New Zealand.

 Built by the Canadian company Select Evolution, it had its opening function on 16 December 2016.

 The 1500 holders of special passes could ride from 17 December, while the park opened to the public on 21 December.

 According to the developer, the 358 ha park with a 1.8 km chairlift and initially 50 km of downhill tracks is the largest facility of its kind in the Southern
Hemisphere.

 The park closed on 13 February as a precaution due to a nearby fire and two days later, most of the park's tree cover had been destroyed in a large wildfire.

 The lift and ziplines have suffered significant damage, and the park's condition is much worse than the operator initially thought.

 No reopening date has been set, and "it won't be a quick fix".
</item 5>

<item 6>
Treasure Island Resort &amp; Casino
In 1993, a 78,000-square-foot expansion was added which created three new restaurants, valet parking, state-of-the-art kitchen, a gift shop, players club,
ballroom and a new entertainment area.

 In the following year, a 137-slip marina and 95-site RV park would open.

 Growth continued as 9,854-square-foot addition for business offices is established in 1995.

 In 1996, Treasure Island made a big step with a $20 million addition and redesign.

 A strategic marketing shift changed the name to Treasure Island Resort & Casino with the addition of new theming and a 250-room hotel transformed Treasure
Island into a destination resort.

 The total square footage has 350,000 with 25,000 square feet designed for meeting space.

 In 2001, an additional 200,000 feet were added to the casino, which included a new great entry, higher ceilings to improve air quality, additional games,
70,000-square-foot office space and 60,000-square-foot warehouse.
</item 6>

<item 7>
Treasure Island Resort &amp; Casino
Treasure Island Resort & Casino began as a bingo hall in 1984 called Island Bingo.

 This building started as a 30,000-square-foot space that seated 1,400 people.

 Through its time of success it began to grow further into Treasure Island after Congress passed the Indian Gaming Regulatory Act of 1988.

 This act required states to negotiate gaming compacts with the Tribe as a way to strengthen tribal governments and improve the quality of life on reservations.

 This act contributed to much tribal success for Prairie Island Indian Community in addition to the entire state of Minnesota.

 Shortly after this in 1989, Prairie Island Indian Community signed a compact with the State of Minnesota which allowed it to expand its gaming operation.

 In 1991, the 30,000-square-foot building was expanded with a 25,000-square-foot addition that created room for additional games.

 Not long after this in 1992, the casino was expanded by an additional 25,000 square feet.

 Growth in the Prairie Island Indian Community was shown through this with the opening of a community center, health care facility as well as improvement to
tribal water and sewer systems.
</item 7>

<item 8>
Glenwood Caverns Adventure Park
Glenwood Caverns Adventure Park is an adventure park located above Glenwood Springs, Colorado, about 160 miles west of Denver.

 Prior to 2003, only cave tours were available until a major expansion took place.

 The park is unique because it sits at an altitude of 7,100 feet on a mountain above Glenwood.

 Today, the park features numerous attractions in addition to the cave tours.
</item 8>

<item 9>
Treasure Island Resort &amp; Casino
An expansion that was completed in fall 2008 included 230 new hotel rooms, 30,000-square-foot event center and a bowling center complete with an arcade area.

 In 2015, Tado Steakhouse was constructed, Tradewinds Buffet was remodeled and the water park & spa construction began.

 The Lagoon and Wave Spa opened February 9, 2016.
</item 9>

<item 10>
Wild West Express Coaster
Wild West Express Coaster is a steel roller coaster operating at Glenwood Caverns Adventure Park in Glenwood Springs, Colorado.

 Wild West Express Coaster opened to the public at Glenwood Caverns Adventure Park on May 25, 2012.
</item 10>

<item 11>
Reef Hawaiian Pro
The Reef Hawaiian Pro is a surfing event held annually on the North Shore, Oahu, Hawaii.

 It is currently the first leg of the Triple Crown of Surfing.

 Surfers compete for a share of $135,000 (men) or $35,000 (women) prize money.

 Since it carries a 6-star rating, the event is critical for those who want to qualify for the ASP World Tour.
</item 11>

<item 12>
Leo's Tavern
Leo's Tavern (Irish: "Tábhairne Leo" ) is a restaurant and pub in the Donegal Gaeltacht, best known as the home of music artists Clannad, Enya and Moya Brennan.

 The pub opened in 1968 and held Irish traditional music sessions nightly, becoming the musical starting block for the children of Leo Brennan, the pub's
founder.

 The current proprietor is Bartley Brennan, one of the youngest of the Brennan siblings.
</item 12>

<item 13>
White Water Landing (Dorney Park)
White Water Landing is a Shoot-the-Chutes ride at Dorney Park & Wildwater Kingdom amusement park in Allentown, Pennsylvania.

 It was built in 1992, 10 years after a sister park named Cedar Point Built a defunct flume using the same name: White Water Landing (Cedar Point).

 This ride is identical to Snake River Falls at Cedar Point in Sandusky, Ohio.

 It is located in the upper side near Hydra the Revenge.
</item 13>

<item 14>
Grace O'Malley
Grace O'Malley (c. 1530 – c. 1603; also Gráinne O'Malley, Irish: "Gráinne Ní Mháille" ) was lord of the Ó Máille dynasty in the west of Ireland, following in
the footsteps of her father Eoghan Dubhdara Ó Máille.

 Commonly known as "Gráinne Mhaol" (anglicised as Granuaile) in Irish folklore, she is a well-known historical figure in 16th-century Irish history.
</item 14>

<item 15>
Millennium Force
Millennium Force is a steel roller coaster built by Intamin at Cedar Point amusement park in Sandusky, Ohio, United States.

 It was the fourteenth roller coaster to be built at the park since Blue Streak opened in 1964.

 Upon completion in 2000, Millennium Force broke six world records and was the world's first Giga Coaster, a roller coaster that exceeds 300 ft in height and
completes a full circuit.

 It was briefly the tallest and fastest in the world until Steel Dragon 2000 opened later the same year.

 The ride is also the third-longest roller coaster in North America after The Beast at Kings Island and Fury 325 at Carowinds.

 It was the first roller coaster to use a cable lift system rather than a traditional chain lift.

 The coaster has a 310 ft , 45-degree lift hill with a 300 ft drop and features two tunnels, three overbanked turns, and four hills.

 It has a top speed of 93 mph .
</item 15>

<item 16>
Register Cliff
Register Cliff is a sandstone cliff and featured key navigational landmark prominently listed in the 19th century guidebooks about the Oregon Trail, and a place
where many emigrants chiseled the names of their families on the soft stones of the cliff it was one of the key checkpoint landmarks for parties heading west
along the Platte River valley west of Fort John, Wyoming which allowed travelers to verify they were on the correct path up to South Pass and not moving into
impassable mountain terrainsgeographically, it is on the eastern ascent of the Continental divide leading upward out of the great plains in the east of the U.S.
state of Wyoming.

 It is notable as a historic landmark for 'registering' hundreds of emigrants on the Oregon Trail (thus also the other northern Emigrant Trails that split off
farther west such as the California Trail and Mormon Trail) who came to follow custom and inscribed their names on its rocks during the western migrations of
the 19th century.

 An estimated 500,000 emigrants used these trails from 1843–1869, with up to one-tenth dying along the way, usually due to disease.
</item 16>

<item 17>
Castle Park (amusement park)
Castle Park, formerly Castle Amusement Park, is a 25-acre amusement park and family amusement center located in Riverside, California.

 The park utilizes a medieval "castle" theme and includes attractions such as a miniature golf course, arcade, and 27 amusement rides including three roller
coasters such as "Merlin's Revenge", a junior rollercoaster, "Screamin' Demon" a spinning Wild Mouse rollercoaster, and "Little Dipper", a children's
rollercoaster.

 The main "castle" themed building, houses the arcade as well as its only dark ride; "Ghost Blasters", an interactive attraction, designed by Sally Corporation,
which can also be found at other amusement parks throughout North America.

 The park was designed, built and operated by Bud Hurlbut, who designed several rides at Knott's Berry Farm.

 Castle Park is currently owned and operated by Palace Entertainment.
</item 17>

<item 18>
Team Hole in the Wall
Team Hole in the Wall is an athletic fundraising initiative managed by the Hole in the Wall Gang Camp.

 Amateur athletes join up to raise a specified amount of funds and receive entrance to a marathon, bike ride or other athletic event in support of seriously ill
children served by The Hole in the Wall Gang Camp or one of its associated camps around the world.

 Established in 2005, Team Hole in the Wall offers entrance into more than two dozen marathons and cycling events, including the New York City Marathon, Boston
Marathon and AngelRide cycling event in Connecticut.

 New Canaan resident and Newman's Own Vice President of Marketing Michael “Mike” Havard ran in the ING New York City Marathon prior to 2004, but in that year he
decided to use his participation to raise funds for The Hole in the Wall Gang Camp, raising nearly $40,000.

 The next year, he served as captain of the first Team Hole in the Wall team of 40 runners, raising $150,000.

 The number of Team Hole in the Wall members and events has risen each year since.

 In 2010, more than 1,800 Team Hole in the Wall members are expected to participate in 20 athletic events.
</item 18>

<item 19>
Luna Park, Schenectady
Roughly seven decades before the Skycoaster rides that now dot various United States amusement parks, Luna/Rexford Park featured an aerial swing ride.
</item 19>

<item 20>
Tanglewood Music and Arts Festival
Tanglewood Music and Arts Festival is an annual two-day music, comedy and arts event held within the grounds of Narrow Water Castle, County Down, Northern
Ireland.

 The festival, founded in 2011, has attracted significant attention both within the local area and around Northern Ireland with buses coming from as far as
Belfast to the event.

 For the 2011 and 2012 festivals Tanglewood was held on one day; however for 2013 it has expanded into a two-day camping festival.
</item 20>
=== END ITEM id=136b388115be4985 ===

=== ITEM id=d3993ab874b1f297 ===
Gold sentences and facts:
Sentence 0: The United States two - dollar bill ( $2 ) is a current denomination of U.S. currency . The third U.S. President ( 1801 -- 09 ) , Thomas Jefferson , is featured on the obverse of the note . The reverse features an engraving of the painting The Declaration of Independence by John Trumbull . Throughout the $2 bill 's pre-1929 life as a large - sized note , it was issued as a United States Note , National Bank Note , silver certificate , Treasury or `` Coin '' Note and Federal Reserve Bank Note . When U.S. currency was changed to its current size , the $2 bill was issued only as a United States Note . Production went on until 1966 , when the series was discontinued . Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design . Two - dollar bills are seldom seen in circulation as a result of banking policies with businesses which has resulted in low production numbers due to lack of demand . This comparative scarcity in circulation , coupled with a lack of public knowledge that the bill is still in production and circulation , has also inspired urban legends and occasionally has created problems for people trying to use the bill to make purchases .
  Fact 0.0: The United States two-dollar bill ($2) is a current denomination of U.S. currency.
  Fact 0.1: Thomas Jefferson was the third U.S. President.
  Fact 0.2: Thomas Jefferson served as President from 1801 to 1809.
  Fact 0.3: Thomas Jefferson is featured on the obverse of the $2 bill.
  Fact 0.4: The reverse of the $2 bill features an engraving of the painting The Declaration of Independence by John Trumbull.
  Fact 0.5: Before 1929, the $2 bill was a large-sized note.
  Fact 0.6: Before 1929, the $2 bill was issued as a United States Note.
  Fact 0.7: Before 1929, the $2 bill was issued as a National Bank Note.
  Fact 0.8: Before 1929, the $2 bill was issued as a silver certificate.
  Fact 0.9: Before 1929, the $2 bill was issued as a Treasury or "Coin" Note.
  Fact 0.10: Before 1929, the $2 bill was issued as a Federal Reserve Bank Note.
  Fact 0.11: When U.S. currency was changed to its current size, the $2 bill was issued only as a United States Note.
  Fact 0.12: Production of the $2 bill went on until 1966, when the series was discontinued.
  Fact 0.13: Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design.
  Fact 0.14: Two-dollar bills are seldom seen in circulation as a result of banking policies with businesses.
  Fact 0.15: The banking policies with businesses resulted in low production numbers due to lack of demand.
  Fact 0.16: The comparative scarcity of $2 bills in circulation, coupled with a lack of public knowledge that the bill is still in production and circulation, has inspired urban legends.
  Fact 0.17: The comparative scarcity of $2 bills and the lack of public knowledge about them have occasionally created problems for people trying to use the bill to make purchases.

Retrieved items:
<item 1>
United States two-dollar bill
The note 's seal and serial numbers were red . The Series of 1928 $2 bill featured the treasury seal superimposed by the United States Note obligation to the
left and a large gray TWO to the right . In 1953 the $2 bill received minor design changes analogous to the $5 United States Note . The treasury seal was made
smaller and moved to the right side of the bill ; it was superimposed over the gray word TWO . The United States Note obligation now became superimposed over a
gray numeral 2 . The reverse remained unchanged . The final change to $2 United States Notes came in 1963 when the motto IN GOD WE TRUST was added to the
reverse over the Monticello . And , because dollar bills were soon to no longer be redeemable in silver , WILL PAY TO THE BEARER ON DEMAND was removed from the
obverse . Two - dollar bills , along with $5 and $100 United States Notes , were officially discontinued in August 1966 , although they remain legal tender .
1976 -- present ( edit ) Series 1976 first day of issue $2 bill with a canceled JFK postage stamp .
</item 1>

<item 2>
United States two-dollar bill
Each note was an obligation of the issuing Federal Reserve Bank and could only be redeemed at the corresponding bank . The obverse of the note featured a
borderless portrait of Thomas Jefferson to left and wording in the entire center . The reverse featured a World War I battleship . Beginning in the 1950s ,
production of $2 bills began to decrease . The relative scarcity of the bills lead some to start saving any they found , with the inevitable result that the
notes became rarer in circulation . Currently , the circulation of $2 bills accounts for around 1 % of the U.S. currency in circulation . Small size notes (
edit ) ( 6.14 × 2.61 in ≅ 156 × 66 mm ) 1928 -- 1966 ( edit ) In 1928 , when all U.S. currency was changed to its current size , the $2 bill was issued only as
a United States Note . The obverse featured a cropped version of Thomas Jefferson 's portrait that had been on previous $2 bills . The reverse featured
Jefferson 's home , Monticello . The note 's seal and serial numbers were red .
</item 2>

<item 3>
United States two-dollar bill
Although they are generally available at most banks , two - dollar bills are usually not handed out arbitrarily except upon specific request by the customer ,
and even then , may cause a delay with a trip to the vault . Rarity ( edit ) The seeming rarity of a $2 bill can be attributed to its low printing numbers as a
Federal Reserve Note . Hoarding of the series due to lack of public knowledge of the $2 bill has resulted in very few bills seen in circulation . After its
initial release , supplies of the Series 1976 two - dollar bill were allowed to dwindle until August 1996 when a new series dated 1995 began to be printed .
This series was only printed for the Federal Reserve Bank of Atlanta . Today , there is a common misconception by the general public that the $2 bill is no
longer being produced . According to the Treasury , it `` receives many letters asking why the $2 bill is no longer in circulation '' .
</item 3>

<item 4>
United States two-dollar bill
In 1976 production of the two - dollar denomination was resumed and the two - dollar bill was finally assigned as a Federal Reserve Note , with a new reverse
design featuring John Trumbull 's depiction of the drafting of the United States Declaration of Independence replacing the previous design of Monticello . It
has remained a current denomination since then . It was estimated that if the two - dollar bill replaced approximately half of the one - dollar bills in
circulation , the federal government would be able to save about $26 million in 1976 dollars ( $112 million adjusted for inflation ) over the period from 1976
to 1981 , due to reduced production , storage , and shipping costs . However , due to their limited use , two - dollar bills are not printed as frequently in a
new series like other denominations , which are produced according to demand . Though some cash registers accommodate the bill , its slot is often used for
things like checks and rolls of coins . Some bill acceptors found in vending machines , self checkout lanes , and other automated kiosks are configured to
accommodate two - dollar bills , even if the fact is not stated on the label .
</item 4>

<item 5>
United States two-dollar bill
Federal Reserve Bank of Minneapolis . Retrieved January 2 , 2018 . Jump up ^ Stone , Suzanne J. ( March -- April 1976 ) . `` The $2 Bill Returns '' ( PDF ) .
The Economic Review . Federal Reserve Bank of Richmond . 62 ( 2 ) . Retrieved December 21 , 2014 . Jump up ^ `` $2.00 still printed ? '' . Ustreas.gov .
Archived from the original on July 25 , 2010 . Retrieved July 27 , 2010 . Jump up ^ `` $2 accepting vending machines '' . 4mega-vending.com . Retrieved February
9 , 2011 . Jump up ^ `` Use The $2 '' . Retrieved October 30 , 2008 . ^ Jump up to : `` Series 2003A $2 '' . USpapermoney.info . Retrieved February 9 , 2011 .
Jump up ^ `` FAQs : Denominations of currency '' . United States Department of the Treasury . Archived from the original on August 25 , 2014 .
</item 5>

<item 6>
United States two-dollar bill
1 Large size 3.3. 2 Small size 4 Visual snapshot 5 Usage 5.1 Lockheed U-2 5.2 Incidents 6 Uncut currency sheets 7 References 8 External links Denomination
overview ( edit ) The denomination of two dollars was authorized under a congressional act , and first used in March 1862 . The denomination was continuously
used until the 1960s ; by this time the United States Note was the only remaining class of U.S. currency the two - dollar bill was assigned to . In 1966 it was
decided to discontinue all United States Notes from production , which included the two - dollar bill . The two - dollar bill initially was not reassigned to
the Federal Reserve Note class of United States currency and was thus fully discontinued ; the Treasury Department cited the two - dollar bill 's low use and
unpopularity as the reason for not immediately resuming use of the denomination .
</item 6>

<item 7>
United States two-dollar bill
In response , the Treasury stated : `` The $2 bill remains one of our circulating currency denominations ... As of April 30 , 2007 there were $1,549,052,714
worth of $2 bills in circulation worldwide . '' Things such as unusual serial numbers ( example : A11111111A ) , and replacement notes designated by a star in
the serial number can raise the collector value . `` Collectible '' two - dollar bills have been made and sold by coin dealers and others in recent years merely
by adding colors and special graphics to regular issue bills by using computer printers . However , these bills are not authorized by the Bureau of Engraving
and Printing ( BEP ) and are not worth anything more than face value on the collectors ' market . Certain conventions and tourism / convention bureaus
capitalize on the scarcity of $2 bills in circulation , encouraging convention attendees and tourists to spend $2 bills in order to illustrate to the host
communities the economic impact that the conventions and tourism bring . Sometimes known as `` SpendTom '' campaigns , the $2 bills linger in the community as a
constant reminder . Some campaigns encourage people to participate in a hunt for the bills in order to win prizes .
</item 7>

<item 8>
United States two-dollar bill
On April 13 , 1976 , the Treasury Department reintroduced the $2 bill as a cost - saving measure . Series 1976 $2 bills were redesigned and issued as a Federal
Reserve Note . The obverse design remains basically unchanged since 1928 and features the same portrait of Jefferson . A green treasury seal and serial numbers
replace the red used on the previous United States Notes . Since the reissue of the bill coincided with the United States Bicentennial , it was decided to use a
bicentennial themed design on the reverse . An engraved rendition ( not an exact reproduction ) of John Trumbull 's The Declaration of Independence replaced
Monticello on the reverse . First day issues of the new $2 bills could be taken to a post office and stamped with the date `` APR 13 1976 '' . In all ,
590,720,000 notes from Series 1976 were printed . Currently , stamped series 1976 $2 bills typically trade for about twice their face value . If the bills were
stamped in an exotic place , the value may be slightly higher .
</item 8>

<item 9>
United States two-dollar bill
When U.S. currency was changed to its current size , the $2 bill was issued only as a United States Note . Production went on until 1966 , when the series was
discontinued . Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design . Two - dollar bills are seldom seen in
circulation as a result of banking policies with businesses which has resulted in low production numbers due to lack of demand . This comparative scarcity in
circulation , coupled with a lack of public knowledge that the bill is still in production and circulation , has also inspired urban legends and occasionally
has created problems for people trying to use the bill to make purchases . Contents ( hide ) 1 Denomination overview 2 Rarity 3 History 3.1 Large - sized notes
3.2 Small size notes 3.2. 1 1928 -- 1966 3.2. 2 1976 -- present 3.3 Series dates 3.3. 1 Large size 3.3.
</item 9>

<item 10>
United States two-dollar bill
Retrieved February 9 , 2011 . CS1 maint : Uses authors parameter ( link ) Jump up ^ Stone , Suzanne J. ( March -- April 1976 ) . `` The $2 Bill Returns '' .
Retrieved February 9 , 2011 . Jump up ^ Bureau of Engraving and Printing . `` Annual Production Figures '' . Archived from the original on March 4 , 2007 .
Retrieved April 14 , 2007 . Jump up ^ `` Series 2009 $2 '' . USpapermoney.info . Retrieved April 29 , 2012 . Jump up ^ `` 2012 BEP Production Info via FOIA '' .
WheresGeorge.com . Retrieved April 29 , 2012 . Jump up ^ `` Series 2013 $2 '' . USpapermoney.info . Retrieved February 19 , 2014 . Jump up ^ `` 1869 $2 Legal
Tender Rainbow Note '' . usrarecurrency.com . Retrieved November 14 , 2015 . Jump up ^ Kathy Lawrence ( May 19 , 2011 ) .
</item 10>
=== END ITEM id=d3993ab874b1f297 ===

=== ITEM id=12869394b1b7576e ===
Gold sentences and facts:
Sentence 0: Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.
  Fact 0.0: Wenling is a coastal county-level city.
  Fact 0.1: Wenling is in the municipal region of Taizhou.
  Fact 0.2: Taizhou is in southeastern Zhejiang province.
  Fact 0.3: Wenling is in China.
  Fact 0.4: In the Wenling dialect, Wenling is called Uen-lin Zy.
Sentence 1: Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.
  Fact 1.0: Ruili is a county-level city of Dehong Prefecture.
  Fact 1.1: Ruili is in the west of Yunnan province.
  Fact 1.2: Yunnan province is in the People's Republic of China.
  Fact 1.3: Ruili's Burmese name is ရွှေလီ.
  Fact 1.4: Ruili's Thai name is เมืองมาว.

Retrieved items:
<item 1>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 1>

<item 2>
Ruili Border Economic Cooperation Zone
Ruili Border Economic Cooperation Zone (RLBECZ) is a Chinese State Council-approved Industrial Park based in Ruili City, Dehong Prefecture, Yunnan, China,
founded in 1992 and was established to promote trade between China and Myanmar.

 The zone connects Ruili with Man-wing City.
</item 2>

<item 3>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 3>

<item 4>
Ruili
Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.

 It is a major border crossing between China and Myanmar, with the town of Muse located across the border.
</item 4>

<item 5>
G56 Hangzhou–Ruili Expressway
The Hangzhou–Ruili Expressway (), commonly referred to as the "Hangrui Expressway" () is an expressway in China that connects the cities of Hangzhou, Zhejiang,
and Ruili, Yunnan, a city on the border with Burma.

 When complete, it will be 2935 km in length.
</item 5>

<item 6>
Taiyang Subdistrict
Taiyang Subdistrict () is a subdistrict of Wafangdian, Dalian District, Liaoning, China.

 It is based around the small town of Taiyang, Taiyangsheng or Taiyangshengxiang, which lies 19 kilometres east by road of Fuzhou, 64 kilometres north by road
from Pulandian.

 To the east is the DFM reservoir.
</item 6>

<item 7>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 7>

<item 8>
Yandang Mountains
Yandang Mountains or Yandangshan (Chinese:  雁蕩山 ,  雁荡山 ,  "Yàndàng Shān",  "Wild Goose Pond Mountain(s)") refers, in the broad sense, to a coastal mountain
range in southeastern Zhejiang province in eastern China, covering much of the prefecture-level city of Wenzhou (from Pingyang County in the south to Yueqing
County in the northeast) and extending to the county-level city of Wenling in Taizhou prefecture.

 The mountain range is divided in two by the Oujiang River, the two parts being the North Yandang and South Yandang.

 More narrowly, Yandangshan is also used more narrowly to refer to Mount Yandang , a specific part of the North Yandang around an ancient caldera near a small
town of the same name (雁荡镇 , "Yàndàng Zhèn").

 The highest peaks of North Yandang are located here, and this is also the main tourist spot.
</item 8>

<item 9>
Dafeng District
Dafeng () is a coastal district under the administration of Yancheng, Jiangsu province, China.

 Located on the Jiangsu North Plain with a coastline of 112 km , Dafeng was historically one of the largest salt-making areas in China and now is famed for its
well preserved eco-system and numerous national conservation parks.

 The district has the largest national nature reserve for a rare deer species, Père David's Deer or Milu (麋鹿 ) in Chinese.

 It borders the prefecture-level city of Taizhou to the southwest.
</item 9>

<item 10>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 10>

<item 11>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 11>

<item 12>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 12>

<item 13>
Changle District
(, Foochow Romanized: Diòng-lŏ̤h) is a district located in eastern Fujian province, China.

 Administered by Fuzhou, it occupies a land area of 648 km2 and a sea area of 1327 km2 .

 Changle was established in the sixth year of Emperor Wu-De (623 AD) during the Tang Dynasty, and it became a county-level city on February 18, 1994.

 The district faces East China Sea and is connected to Mawei district by the Min River.

 Due to an increase in businesses, the province is now one of the richest province in China.

 The city was upgraded into a district on August 2017 by a government proposal.
</item 13>

<item 14>
Wanding Border Economic Cooperation Zone
Wanding Border Economic Cooperation Zone (WTBECZ) is a Chinese State Council-approved Industrial Park based in Wanding Town, Ruili City, Dehong Prefecture,
Yunnan, China, founded in 1992 and was established to promote trade between China and Myanmar.

 The zone spans 6 km sq. and is focuses on developing trading, processing, agriculture resources and tourism.
</item 14>

<item 15>
Jiangxia Tidal Power Station
The Jiangxia Tidal Power Station (江厦潮汐电站) is the fourth largest tidal power station in the world, located in Wuyantou, Wenling City, Zhejiang Province, China.

 Although the proposed design for the facility was 3,000 kW, the current installed capacity is 3,200 kW, generated from one unit of 500 kW, one unit of 600 kW,
and three units of 700 kW, totalling the installed capacity to 3,200 kW.

 Proposals were made to install a sixth 700 kW unit, but this has not yet been installed.

 The facility generates up to 6.5 GWh of power annually.
</item 15>

<item 16>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 16>

<item 17>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 17>

<item 18>
Shanxi–Henan–Shandong Railway
The Shanxi–Henan–Shandong Railway () or the Jinyulu Railway, also known as the Shanxi South Central Railway or the Watang–Rizhao Railway, is an electrified
double-track heavy freight railway across northern China.

 The line runs 1260 km from the village of Watang in Lüliang, Shanxi Province to the port of Rizhao in Shandong Province, and is named after the three provinces
through which it passes Jin (Shanxi), Yu (Henan) and Lu (Shandong).

 The line is the world's longest heavy freight railway and is designed to facilitate the export of coal from Shanxi to overseas markets.

 The line can accommodate train speeds of up to 120 km/h .
</item 18>

<item 19>
Dali–Ruili Railway
The Dali–Ruili Railway or Darui Railway (), is a single-track electrified railroad under construction in Yunnan Province of Southwest China.

 The line is slated to run 336.39 km from Dali in central Yunnan to Ruili in southwestern Yunnan on the border with Myanmar.

 The line traverses rugged terrain, and bridges and tunnels will account for 75% of the total track length, including a 36-km tunnel through the Gaoligong
Mountains.

 Construction began in May 2011 and is scheduled to take six years.

 Cities and towns along route include Dali, Yangbi Yi Autonomous County, Yongping County, Baoshan, Mang City (also known as Mangshi or Dehong) and Ruili.
</item 19>

<item 20>
Xujiacao Changle Station
Xujiacao Changle Station () is a station on Line 1 of the Ningbo Rail Transit that started operations on 30May 2014.

 It is situated over Wangchun Road () and Xinyuan Road () in the Haishu District of Ningbo City, Zhejiang Province, eastern China.
</item 20>
=== END ITEM id=12869394b1b7576e ===

=== ITEM id=700e2757ab92cc86 ===
Gold sentences and facts:
Sentence 0: Claudio Giovanni Antonio Monteverdi (] ; 15 May 1567 (baptized) – 29 November 1643) was an Italian composer, string player and choirmaster.
  Fact 0.0: Claudio Giovanni Antonio Monteverdi was baptized on 15 May 1567.
  Fact 0.1: Claudio Giovanni Antonio Monteverdi died on 29 November 1643.
  Fact 0.2: Claudio Giovanni Antonio Monteverdi was an Italian composer.
  Fact 0.3: Claudio Giovanni Antonio Monteverdi was an Italian string player.
  Fact 0.4: Claudio Giovanni Antonio Monteverdi was an Italian choirmaster.
Sentence 1:  A composer of both secular and sacred music, and a pioneer in the development of opera, he is considered a crucial transitional figure between the Renaissance and the Baroque periods of music history.
  Fact 1.0: Monteverdi composed both secular and sacred music.
  Fact 1.1: Monteverdi was a pioneer in the development of opera.
  Fact 1.2: Monteverdi is considered a crucial transitional figure between the Renaissance and the Baroque periods of music history.
Sentence 2: Georges Bizet (] ; 25 October 18383 June 1875), registered at birth as Alexandre César Léopold Bizet, was a French composer of the romantic era.
  Fact 2.0: Georges Bizet was born on 25 October 1838.
  Fact 2.1: Georges Bizet died on 3 June 1875.
  Fact 2.2: Georges Bizet was registered at birth as Alexandre César Léopold Bizet.
  Fact 2.3: Georges Bizet was a French composer.
  Fact 2.4: Georges Bizet was a composer of the romantic era.
Sentence 3:  Best known for his operas in a career cut short by his early death, Bizet achieved few successes before his final work, "Carmen", which has become one of the most popular and frequently performed works in the entire opera repertoire.
  Fact 3.0: Georges Bizet is best known for his operas.
  Fact 3.1: Bizet's career was cut short by his early death.
  Fact 3.2: Bizet achieved few successes before his final work.
  Fact 3.3: Bizet's final work is 'Carmen'.
  Fact 3.4: Carmen has become one of the most popular works in the entire opera repertoire.
  Fact 3.5: Carmen is one of the most frequently performed works in the entire opera repertoire.

Retrieved items:
<item 1>
L'Orfeo discography
These lists show the audio and visual recordings of the opera "L'Orfeo" by Claudio Monteverdi.

 The opera was first performed in Mantua in 1607, at the court of Duke Vincenzo Gonzaga, and is one of the earliest of all operas.

 The first recording of "L'Orfeo" was issued in 1939, a freely adapted version of Monteverdi's music edited by Giacomo Benvenuti, given by the orchestra of La
Scala Milan conducted by Ferrucio Calusio.

 In 1949 the Berlin Radio Orchestra under Helmut Koch recorded the complete opera, on long-playing records (LPs).

 The advent of LP recordings was, as Harold Schonberg later wrote, an important factor in the postwar revival of interest in Renaissance and Baroque music, and
from the mid-1950s recordings of "L'Orfeo" have been issued on many labels.

 Koch's landmark version was reissued in 1962, when it was compared unfavourably with others that had by then been issued.
</item 1>

<item 2>
The entries span opera, music, theatre, literature and Renaissance history. Bernhard Bötel sang roles from Mozart to Verdi; operas range from Gluck and Hasse to
Rossini and later composers. Commedia dell’arte’s masked stock characters, improvisation and lazzi are described. Musical highlights include Tchaikovsky’s
Second Piano Concerto, Debussy’s *Masques* and Bartók’s quartets. Other topics include Verdi’s Busseto theatre,
</item 2>

<item 3>
Armand Castelmary
Armand Castelmary, real name Comte Armand de Castan, born Toulouse 16 August 1834, died New York City 10 February 1897, was a French operatic bass.

 He created roles in three major premieres at the Paris Opera – Don Diego in "L'Africaine" by Meyerbeer (1865), the Monk in Verdi's "Don Carlos" (1867), and
Horatio in Ambroise Thomas's "Hamlet" (1868).

 Castelmary also appeared at opera houses in England and the United States, and died onstage at the Metropolitan Opera House, New York, during a performance of
"Martha" by Friedrich von Flotow.
</item 3>

<item 4>
Claudio Monteverdi
Claudio Giovanni Antonio Monteverdi (] ; 15 May 1567 (baptized) – 29 November 1643) was an Italian composer, string player and choirmaster.

 A composer of both secular and sacred music, and a pioneer in the development of opera, he is considered a crucial transitional figure between the Renaissance
and the Baroque periods of music history.
</item 4>

<item 5>
John Whenham
John Whenham is an English musicologist and academic who specializes in early Italian baroque music.

 He earned both a Bachelor of Music and a Master of Music from the University of Nottingham, and a Doctor of Philosophy from the University of Oxford.

 He is a leading expert on the life and works of Claudio Monteverdi, and is the author of the books "Duet and Dialogue in the Age of Monteverdi" (Ann Arbor,
Michigan: University Microfilms International, 1982) "Monteverdi, 'Orfeo' " (London: Cambridge University Press, 1986), "Monteverdi, Vespers (1610)" (Cambridge
University Press, 1997), and "The Cambridge Companion to Monteverdi" (with Richard Wistreich, Cambridge University Press, 2007).

 For five years he was co-editor of the journal "Music & Letters".

 He currently serves on the board of the Birmingham Early Music Festival and is head of the music history department at the University of Birmingham.
</item 5>

<item 6>
Symphony in C (Bizet)
Soon thereafter, Bizet's first British biographer Douglas Charles Parker (1885–1970) showed the manuscript to the conductor Felix Weingartner, who led the first
performance in Basel, Switzerland, on 26 February 1935.
</item 6>

<item 7>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 7>

<item 8>
Béla Bartók
Béla Viktor János Bartók ( ; ] ; 25 March 1881 – 26 September 1945) was a Hungarian composer, pianist and an ethnomusicologist.

 He is considered one of the most important composers of the 20th century; he and Liszt are regarded as Hungary's greatest composers .

 Through his collection and analytical study of folk music, he was one of the founders of comparative musicology, which later became ethnomusicology.
</item 8>

<item 9>
List of major opera composers
This list provides a guide to opera composers, as determined by their presence on a majority of compiled lists of significant opera composers.

 (See the "Lists Consulted" section for full details.)

 The composers run from Jacopo Peri, who wrote the first ever opera in late 16th century Italy, to John Adams, one of the leading figures in the contemporary
operatic world.

 The brief accompanying notes offer an explanation as to why each composer has been considered major.

 Also included is a section about major women opera composers, compiled from the same lists.

 For an introduction to operatic history, see opera.

 The organisation of the list is by birthdate.
</item 9>

<item 10>
Bernhard Bötel’s roles ranged from Mozart’s Belmonte to Verdi’s Duke of Mantua. The entries survey operas across eras: Gluck’s reform works *Orfeo ed Euridice*
(1762) and *Paride ed Elena* (1770); Hasse’s *Romolo ed Ersilia* (1765); Rossini’s *Mosè in Egitto* (1818); and later works by Donizetti, Bernstein,
</item 10>

<item 11>
Debussy’s *Masques* (1904), premiered by Ricardo Viñes in 1905, evokes existential tragedy amid his marital separation. Elizabeth Barrett Browning’s 44 *Sonnets
from the Portuguese* (written 1845–46; published 1850) remain popular. Bartók (1881–1945), Hungarian composer and ethnomusicology pioneer, wrote six influential
quartets. His Sixth, begun in Switzerland in 1939 and completed
</item 11>

<item 12>
Roma Symphony (Bizet)
The Symphony in C "Roma" is the second of Georges Bizet's symphonies.

 Unlike his first symphony, also in C major, which was written quickly at the age of 17, "Roma" was written over an eleven-year span, between the ages of 22 and
33 (he died at age 36).

 Bizet was never fully satisfied with it, subjecting it to a number of revisions, but died before finishing his definitive version.

 All four movements were performed in his lifetime, but never all on the same occasion.

 The full symphony in its latest revision was premiered in 1875, after his death.

 It is perhaps because of Bizet's dissatisfaction that the work is often said to be "unfinished".

 However, in the form in which it exists today, it is a complete work and is fully scored.

 It has been recorded a number of times but is not often heard on the concert platform.
</item 12>

<item 13>
The material surveys Italian opera history and related figures. Verdi’s Busseto theatre opened in 1868, seats 300, and occupies the former Pallavicino fortress.
Verdi studied under Ferdinando Provesi from age 11; French composer Ambroise Thomas wrote *Mignon* and *Hamlet*, whose 1868 premiere featured bass Armand
Castelmary, later famed for dying onstage in New York. Monteverdi, a Renaissance-to-Baroque pioneer,
</item 13>

<item 14>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 14>

<item 15>
Georges Bizet
Georges Bizet (] ; 25 October 18383 June 1875), registered at birth as Alexandre César Léopold Bizet, was a French composer of the romantic era.

 Best known for his operas in a career cut short by his early death, Bizet achieved few successes before his final work, "Carmen", which has become one of the
most popular and frequently performed works in the entire opera repertoire.
</item 15>

<item 16>
Symphony in C (Bizet)
The Symphony in C is an early work by the French composer Georges Bizet.

 According to "Grove's Dictionary", the symphony "reveals an extraordinarily accomplished talent for a 17-year-old student, in melodic invention, thematic
handling and orchestration."

 Bizet started work on the symphony in C major on 29 October 1855, four days after turning 17, and finished it roughly a month later.

 It was written while he was studying at the Paris Conservatoire under the composer Charles Gounod, and was evidently a student assignment.

 Bizet showed no apparent interest in having it performed or published, and the piece was never played in his lifetime.

 He used certain material from the symphony in later works, however.

 There is no mention of the work in Bizet's letters, and it was unknown to his earlier biographers.

 His widow, Geneviève Halévy (1849–1926), gave the manuscript to Reynaldo Hahn, who left it along with other papers to the archives of the conservatory library,
where it was found in 1933 by Jean Chantavoine.
</item 16>

<item 17>
L'Orfeo discography
The 1969 recording by Nicholas Harnoncourt and the Vienna Concentus Musicus, using Harnoncourt's edition based on period instruments, was praised for "making
Monteverdi's music sound something like the way he imagined".

 In 1981 Siegfried Heinrich, with the Early Music Studio of the Hesse Chamber Orchestra, recorded a version which re-created the original Striggio libretto
ending, adding music from Monteverdi's 1616 ballet "Tirsi e Clori" for the Bacchante scenes.

 Among more recent recordings, that of Emmanuelle Haïm has been praised for its dramatic effect.

 The 21st century has seen the issue of an increasing number of recordings on DVD.
</item 17>

<item 18>
Stattkus-Verzeichnis
The Stattkus-Verzeichnis (SV) is a catalogue of the musical compositions of the Italian composer Claudio Monteverdi.

 The catalogue was published in 1985 by Manfred H. Stattkus ("Claudio Monteverdi: Verzeichnis der erhaltenen Werke").

 A free, basic second edition of the catalogue is available online.
</item 18>

<item 19>
Giuseppe Verdi
Giuseppe Fortunino Francesco Verdi (] ; 9 or 10 October 1813 – 27 January 1901) was an Italian opera composer.
</item 19>

<item 20>
Benjamin Britten
Edward Benjamin Britten, Baron Britten {'1': ", '2': ", '3': ", '4': "} (22 November 1913 – 4 December 1976) was an English composer, conductor and pianist.

 He was a central figure of 20th-century British classical music, with a range of works including opera, other vocal music, orchestral and chamber pieces.

 His best-known works include the opera "Peter Grimes" (1945), the "War Requiem" (1962) and the orchestral showpiece "The Young Person's Guide to the Orchestra"
(1945).
</item 20>
=== END ITEM id=700e2757ab92cc86 ===
