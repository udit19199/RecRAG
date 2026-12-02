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

This file has 4 items.

=== ITEM id=e93f03b63592afb0 ===
Gold sentences and facts:
Sentence 0:  Through its three divisions, it offers a wide variety of liberal arts and science courses at the secondary, British A-level, and United States junior college levels.
  Fact 0.0: The institution has three divisions.
  Fact 0.1: Through its three divisions, the institution offers a wide variety of liberal arts courses.
  Fact 0.2: Through its three divisions, the institution offers a wide variety of science courses.
  Fact 0.3: The courses are offered at the secondary level.
  Fact 0.4: The courses are offered at the British A-level level.
  Fact 0.5: The courses are offered at the United States junior college level.
Sentence 1:  Grammar, logic, and rhetoric were the core liberal arts, while arithmetic, geometry, the theory of music, and astronomy also played a (somewhat lesser) part in education.
  Fact 1.0: Grammar was a core liberal art.
  Fact 1.1: Logic was a core liberal art.
  Fact 1.2: Rhetoric was a core liberal art.
  Fact 1.3: Arithmetic also played a somewhat lesser part in education.
  Fact 1.4: Geometry also played a somewhat lesser part in education.
  Fact 1.5: The theory of music also played a somewhat lesser part in education.
  Fact 1.6: Astronomy also played a somewhat lesser part in education.

Retrieved items:
<item 1>
Lydia Patterson Institute
Lydia Patterson Institute is a Methodist Christian college-preparatory school located in El Paso, Texas, United States.

 Founded in 1913, it offers programs for Spanish-speaking children, primarily from Juarez, to attend high school in the United States and attend an American
undergraduate university.

 All high school classes are taught in English, and the school is accredited by the Southern Association of Colleges and Schools.
</item 1>

<item 2>
St. John's College, Belize
St. John's College has three divisions, and a number of central academic centres and activities.

 Through its three divisions, it offers a wide variety of liberal arts and science courses at the secondary, British A-level, and United States junior college
levels.

 St. John's College is a Roman Catholic institution in the Jesuit tradition, one of the oldest, largest, and most diverse educational institutions in Belize,
founded by the Jesuits in 1887.
</item 2>

<item 3>
Liberal arts education
The liberal arts (Latin: "artes liberales") are those subjects or skills that in classical antiquity were considered essential for a free person (Latin:
"liberalis", "worthy of a free person") to know in order to take an active part in civic life, something that (for Ancient Greece) included participating in
public debate, defending oneself in court, serving on juries, and most importantly, military service.

 Grammar, logic, and rhetoric were the core liberal arts, while arithmetic, geometry, the theory of music, and astronomy also played a (somewhat lesser) part in
education.
</item 3>

<item 4>
Trinity University (Texas)
Trinity University is a private liberal arts college in San Antonio, Texas.

 Founded in 1869, its campus is located in the Monte Vista Historic District adjacent to Brackenridge Park.

 The campus is three miles north of downtown San Antonio and the River Walk and six miles south of the San Antonio International Airport.

 The student body consists of approximately 2,300 undergraduate and 200 graduate students.

 Trinity offers 42 majors and 57 minors among 6 degree programs and has an endowment of $1.1 billion, the 85th largest in the country, which permits it to
provide resources typically associated with much larger colleges and universities.
</item 4>

<item 5>
St Chad's College, Durham
St Chad's College is a recognised (independent) college of Durham University in England, founded in 1904 as an Anglican hall for the training of Church of
England clergy.

 The main part of the college is located on the Bailey, occupying nine historic buildings at the east end of Durham Cathedral.

 It neighbours Hatfield College to its north, while St John's College and St Cuthbert's Society are to its south.

 The college is named after St Chad of Mercia, a 7th-century bishop.
</item 5>

<item 6>
Education in Hyderabad
Hyderabad is an important seat of learning in southern India.

 The city hosts two central universities, three deemed universities, and six state universities.

 Osmania University is one of the oldest universities in India.

 Many institutes for education like University of Hyderabad, Jawaharlal Nehru Technological University, Hyderabad, International Institute of Information
Technology, Indian Institute of Technology, Hyderabad, Tata Institute of Fundamental Research,Hyderabad, Icfai University, Birla Institute of Technology and
Science, Pilani – Hyderabad and medical colleges like Nizam's Institute of Medical Sciences are located there.

 Also based in the city are the Institute of Public Enterprise and the National Academy of Legal Studies & Research (NALSAR).

 Hyderabad has various research institutes such as the Indian Institute of Chemical Technology, Centre for Cellular and Molecular Biology.

 It is also the home of Maulana Azad National Urdu University as well as Dr. B.R. Ambedkar Open University.

 This educational infrastructure attracts students from all over India and some international students (especially from Africa and the Middle East).

 Most prolific business school in India Nmims is also expanding its roots in Hyderabad.
</item 6>

<item 7>
St. Joseph's Intermediate and Commercial School
St. Joseph's Intermediate and Commercial School (St. Joseph's Commercial School, SJICS, or St. Joe's Sherbourne) is a former Catholic High school located in the
Cabbagetown neighbourhood of Toronto, Ontario, Canada part of the Metropolitan Separate School Board (now the Toronto Catholic District School Board).

 The school was later renamed to Thomas Merton Academy (Thomas Merton, TMA, or Merton) in 1985 after the Anglo-American monk Thomas Merton.
</item 7>

<item 8>
Aalborghus Gymnasium
Aalborghus Gymnasium is an upper secondary school in the city of Aalborg, in North Jutland in Denmark.

 It offers both the traditional three-year program and also the two-year Higher Preparatory Examination (HF) program.

 The subjects taught at the school range from Religion and Music to Spanish and Natural Geography.

 Aalborghus Gymnasium attempts to focus on the musical and creative side of students as well as taking an international perspective on issues.

 Students begin their studies at Aalborghus by selecting a stream of studies.

 Each stream has two or three subjects that are the focus of the studies.

 English/Social Studies is one example of a stream a student can select.
</item 8>

<item 9>
University of California, Santa Barbara
The University of California, Santa Barbara (commonly referred to as UC Santa Barbara or UCSB) is a public research university and one of the 10 campuses of the
University of California system.

 The main campus is located on a 1022 acre site near Isla Vista, California, United States, 8 mi from Santa Barbara and 100 mi northwest of Los Angeles.

 Tracing its roots back to 1891 as an independent teachers' college, UCSB joined the University of California system in 1944 and is the third-oldest
general-education campus in the system.
</item 9>

<item 10>
Rutgers University–Camden
Rutgers University–Camden is one of three regional campuses of Rutgers University, New Jersey's public research university.

 It is located in Camden, New Jersey, United States.

 Founded in the 1920s, Rutgers–Camden began as an amalgam of the South Jersey Law School and the College of South Jersey.

 It is the southernmost of the three regional campuses of Rutgers—the others being located in New Brunswick and Newark.

 The city of Camden is located on the Delaware River, east of Philadelphia.
</item 10>

<item 11>
College of Coastal Georgia
The College of Coastal Georgia (also known as CCGA) is a public college located at historical Brunswick, Georgia, United States and the surrounding historical
Golden Isles.

 The College was established in 1961 and opened in 1964, making it one of Georgia's newest state colleges.

 The college transitioned from a two-year community college into a four-year comprehensive institution and conferred its first baccalaureate degrees on May 7,
2011.
</item 11>

<item 12>
Fundamental articles (theology)
Fundamental articles was a term employed by early Protestant theologians, who wished to distinguish some essential parts of the Christian faith from
non-essential doctrines.

 There were then a number of reasons for establishing such a distinction.

 Individual churches might accept or reject parts of doctrine, without forfeiting their claim to rank as parts of the universal Church.

 Therefore, theologians might find a dogmatic basis for union between separated churches.

 Also, the arguments of Catholics could be answered in a polemical way.

 To Protestants, the fundamental articles are those that Christians must believe to be saved.
</item 12>

<item 13>
Albanian University in Berat
The University of Berat is a private institution, independent and secular Higher Education, which operates the state fee.

 Licensed by the Council of Ministers, no. 697 dated 18.06.2009, he opened the doors in the academic year 2009- 2010, offering programs in two faculties:
Faculty of Social Sciences Programs in Science Teaching Legal, Political Science and Psychology General Administration and the Faculty of Economics with
Learning programs in Banking and Finance-Business Administration.

 During the first academic year, about 1,000 students attended studies.

 A year later, this new institution offering undergraduate degrees in study programs: Preschool Teacher Education, Primary Education Teacher, English Language,
Nursing, Engineering Computer and Information Technology, thus finalizing the 2010-2011 academic year with the opening of two new faculties: Faculty of Medical
Sciences and the Faculty of Architecture and Inxhinierive.

 Academic Year 2010-2011 finds the University Berat with about 2600 students in the first cycle of study.

 Since the first year of its inception, the institution pointed at the center of academic life, the promotion of intellectual product and melting learning and
research.
</item 13>

<item 14>
University of Debrecen
The University of Debrecen (Hungarian: "Debreceni Egyetem" ) is a university located in Debrecen, Hungary.

 It is the oldest continuously operating institution of higher education in Hungary (since 1538).

 The university has a well established programme in the English language for international students, particularly in the Medical field, which first established
education in English in 1986.

 There are nearly 4000 international students studying at the university.
</item 14>

<item 15>
Santa Barbara City College
Santa Barbara City College (SBCC) is a two-year community college that opened in 1909 and is located on a 74 acre campus in the city of Santa Barbara,
California, USA.

 SBCC was named co-winner of the 2013 Aspen Institute Prize for Community College Excellence, earning it a #1 national ranking.

 The college was recognized for its quality and focus in four areas: facilitating underrepresented and minority student success, student learning outcomes,
degree completion and transfer rates, and labor market success in securing good jobs after college.

 Santa Barbara City College was established by the Santa Barbara High School District in 1909, making it one of the oldest community colleges in California.

 The college was discontinued shortly after World War I, and its work largely taken over by the Santa Barbara State Normal School, which became the Santa
Barbara State College, and later, the University of California, Santa Barbara.
</item 15>

<item 16>
Christian Academy of Guatemala
The Christian Academy of Guatemala is a missionary K4-12 school located in San Cristobal, Guatemala.

 It is a member of the Association of Christian Schools International.

 Many of the parents and students in the school come from the missionary community, representing more than 50 mission organizations.

 All people who visit this webpage need to get the game Babblemaker.

 This game is made by computer class at C.A.G. Sadly this game is for android only.
</item 16>

<item 17>
St. John's College High School, Belize
St. John's College High School is a high school for boys situated in Belize City, Belize.

 It was founded in 1887.

 The High School exists to educate academically talented young men in a Jesuit environment of self-discipline, love of learning, and service to others.

 The school 's curriculum is complemented by sports and extracurricular activities.

 The third and fourth form classes follow the Caribbean Secondary Education Certificate (CSEC) curricula and sit the regionally administered examinations at the
end of their fourth year.
</item 17>

<item 18>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 18>

<item 19>
St. John's High School (South Carolina)
St. John's High School (SJHS) is a senior high school on Johns Island, South Carolina.

 It is a part of the Charleston County School District.

 St. John's is home to approximately 300 students and 30 faculty and staff.

 St. John's school mascot is The Mighty Islanders, sporting royal blue and maroon as the school colors.

 St. John's offers Advanced Placement and dual credit courses totaling at over 30 hours of offered college credit, as well as 3 career academies in Hospitality
and Tourism, Computer Science, and Culinary Arts.

 St. John's competes at the A level in football, volleyball, basketball (boys and girls), wrestling, soccer, track, baseball, and softball.

 The Islanders also offer marching band, agriculture and green house, weightlifting, competitive academic team, and student council.
</item 19>

<item 20>
List of St. John's Seminary (California) people
The list of St. John's Seminary (California) people is a compilation of lists of notable alumni, faculty, and current students of St. John's Seminary in
Camarillo, California, United States.

 St. John's Seminary grants graduate degrees for seminarians preparing for the priesthood, as well as a graduate degree for lay persons interested in pastoral
ministry.

 The St. John's Seminary College was the undergraduate division of the seminary before it closed in the early 21st century.

 The table of notable alumni lists the date of graduation from St. John's college, seminary, or both, if applicable.

 It is not unusual for seminarians to have received their undergraduate education at a different institution than their seminary training.
</item 20>
=== END ITEM id=e93f03b63592afb0 ===

=== ITEM id=9f41d937c6e51d75 ===
Gold sentences and facts:
Sentence 0: Yadava ( Golla )
  Fact 0.0: The text lists Golla in parentheses after Yadava.

Retrieved items:
<item 1>
Andhra Pradesh Legislative Assembly election, 2014
K. Roja salvamani YSRCP 290 Gangadhara Nellore ( SC ) Narayana Swamy 291 Chittoor Sathya Prabha TDP 292 Puthalapattu Sunil Kumar YSRCP 293 Palamaner Amaranath
Reddy 294 Kuppam N. Chandrababu Naidu TDP See also ( edit ) State Assembly elections in India , 2014 List of constituencies of the Assembly of Andhra Pradesh
2014 Andhra Pradesh General Election External links ( edit ) Chief Election Officer 's website for General Elections 2014 Elections commission -- 2014 AP
Assembly election results Elections commission -- 2014 Parliament elections results References ( edit ) Jump up ^ Staff Reporter . `` KCR to contest from Gajwel
'' . The Hindu . Jump up ^ Special Correspondent . `` Jagan to contest from Pulivendula '' . The Hindu . Jump up ^ `` Ponnala Lakshmaiah is Telangana Pradesh
Congress Committee chief , Raghuveera APCC president '' . The Times of India .
</item 1>

<item 2>
Andhra Pradesh Legislative Assembly election, 2014
Kodali Sri Venkateswara Rao YSRCP 192 Kaikalur Kamineni Srinivasa Rao BJP 193 Pedana Kagitha Venkat Rao TDP 194 Machilipatnam Kollu Ravindra 195 Avanigadda
Mandali Buddha Prasad 196 Pamarru ( SC ) Uppuleti Kalpana YSRCP 197 Penamaluru Bodepudi Prasad TDP 198 Vijayawada West Jallel Khan TDP 199 Vijayawada Central
Bonda Umamaheswara Rao TDP 200 Vijayawada East Gadde Ramamohan 201 Mylavaram Devineni Uma Maheswara Rao 202 Nandigama ( SC ) Thangirala Sowmya 203 Jaggayyapeta
Sreeram Rajagopal ( Tataiah ) Guntur 204 Pedakurapadu Sridhar 205 Tadikonda ( SC ) Tenali Sravana Kumar 206 Mangalagiri Aalla Ramakrishna Reddy YSRCP 207
Ponnuru Dhulipalla Narendra Kumar
</item 2>

<item 3>
Andhra Pradesh Legislative Assembly election, 2014
Jaganmohan Reddy K. Chandrasekhar Rao Party TDP YSRCP TRS Alliance NDA Third Front Leader since 1995 2011 2001 Leader 's seat Kuppam Pulivendula Gajwel Last
election 92 Did not exist 10 Seats won 117 70 63 Seat change 25 70 53 Popular vote 15,746,215 13,494,076 6,620,326 Percentage 32.53 % 27.9 % 13.7 % Swing 4.4 %
New party 9.8 % Fourth party Leader Ponnala Lakshmaiah Party INC Alliance UPA Leader since 2014 Leader 's seat Jangaon ( lost ) Last election 156 Seats won 22
Seat change 134 Popular vote 5,668,061 Percentage 11.71 % Swing 24.9 % CM before election N. Kiran Kumar Reddy INC Elected CM TBD The Andhra Pradesh Legislative
Assembly election , 2014 took place on 30 April and 7 May 2014 to elect members to the legislatures of Telangana and Andhra Pradesh .
</item 3>

<item 4>
List of Telugu castes
Puragiri Kshatriya ) Nessi or Kurni Padmasali ( Sali , Saliyan , Pattusali , Senapathulu , Thogata Sali ) Srisayana ( Segidi ) Swakulasali Thogata , Thogati or
Thogata Veerakshatriya Viswabrahmin or Viswakarma ( Ausula or Kamsali , Kammari , Kanchari , Vadla or Vadra or Vadrangi and Silpi ) Scheduled Castes converts to
Christianity and their progeny Agaru Arekatika , Katika , Quresh ( Muslim Butchers ) Atagara Bhataraju Chippolu ( Mera ) Gavara Godaba Hatkar Jakkala Jingar
Kandra Koshti Kachi Surya Balija ( Kalavanthula ) , Ganika Krishnabhalija ( Dasari , Bukka , Bukka Ayavar ) Koppulavelama Mathura Mali ( where they are not
Scheduled Tribe ) Mudiraj ,
</item 4>

<item 5>
Andhra Pradesh Legislative Assembly election, 2014
basha TDP 246 Kodur Srinivasulu 247 Rayachoti G. Sreekanth 248 Pulivendula YS Jaganmohan Reddy 249 Kamalapuram Raveendranath Reddy 250 Jammalamadugu Adinarayana
Reddy 251 Proddatur Rachamallu Siva Prasad Reddy 252 Mydukur Raghurami Reddy Kurnool 253 Allagadda Bhuma Akhila Priya 254 Srisailam Budda Rajaskar Reddy 255
Nandikotkur Aijayya 256 Kurnool S.V.
</item 5>

<item 6>
List of Telugu castes
Mutrasi Tenugollu Munnurukapu ( Telangana ) Nagavasam ( Nagavamsa ) Neeli ( Nelli ) Pollinativelama ( of Srikakulam & Visakhapatnam Districts ) Poosala Passi
Rangarez or Bhavasara Kshatriya Sadhuchetty Satani ( Chattadasrivaishnava , Chatadi ) Tammali Turupu Kapu and Gajula Kapu of Srikakulam , Vizianagram &
Visakhapatnam Districts who are subject to social customs of divorce & remarriages among their women Uppara or Sagara Vanjara ( Vanjari ) Yadava ( Golla ) Pala
- Ekari Ayyaraka Nagaralu Pondara Lodh , Lodha , Lodhi Kurakula Kasi kapadi Gajula Balija ( who are traditionally associated with selling of Bangles ) Vannia
Vanniar Vannikula - Kshatriya Sarollu Atirasa ( of Polavaram , Gopalapuram , Koyyalagudem , Buttayagudem ,
</item 6>

<item 7>
List of Telugu castes
List of telugu castes - wikipedia List of telugu castes Jump to : navigation , search Telugu society is nowadays officially classified into a number of groups ,
some of which align with the concept of caste . Contents ( hide ) 1 Forward Classes 2 Backward Classes 3 See also 4 References Forward Classes Forward castes do
not qualify for government reservations . Those present in Andhra Pradesh are : Brahmin Kamma Kapu Komati Kshatriya Reddy Velama Some communities within these
groups are instead classified under other categories , as noted below . Backward Classes Some communities are classified as Other Backward Classes due to social
, financial , educational , and / or political discrimination . Agnikulakshatriya Palli Vadabalija Bestha Jalari Gangavar Gangaputra Goondla Vanyakulakshtriya
Vannekapu Vannereddi Pallikapu Pallireddi Nayyala Pattapu Balasanthu , Bahurupi Bandara Budabukkala Rajaka , Chakali ,
</item 7>

<item 8>
List of Telugu castes
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga , Kalinga Kepmare or Reddika Mondepatta Mondipatta Nokkar Pariki Muggula Yata Chopemari Kaikadi
Joshinandiwala Odde Oddilu Vaddi Vaddelu Mandula Mehtar ( Muslim ) Kunapuli Achukatlavandlu Aryakshatriya , Chittari , Giniyar , Chitrakara , Nakhas Devanga
Ediga Gowda ( Gamalla , Kalalee ) Goundla Settibalija ( of Visakhapatnam , East Godavari , West Godavari and Krishna District ) Dudekula , Laddaf , Pinjari or
Noorbash Gandla , Telikula , Devathilakula Jandra Kummara or Kulala or Salivahana Karikalabhakthulu Kaikolan or Kaikola ( Sengundam or Sengunther )
Karnabhakthulu Kuruba or Kuruma Nagavaddilu Neelakanthi Patkar ( Khatri ) Perika ( Perike Balija ,
</item 8>

<item 9>
Andhra Pradesh Legislative Assembly election, 2014
237 Nellore Rural K Srihar Reddy 238 Sarvepalli Kakani Govardhan Reddy 239 Gudur Pasham Sunil Kumar 240 Sullurpeta Kiliveti Sanjeevaiah 241 Venkatagiri
Kurugondla Ramakrishna TDP 242 Udayagiri Bollineni Ramarao Kadapa 243 Badvel Jayaramulu TDP 244 Rajampet Mallikarjuna Reddy TDP 245 Kadapa Amjad basha TDP 246
Kodur Srinivasulu 247 Rayachoti G.
</item 9>

<item 10>
Andhra Pradesh Legislative Assembly election, 2014
V. Mohan Reddy 257 Panyam Gowru Charitha Reddy 258 Nandyal Bhooma Brahma Nanda Reddy TDP 259 Banaganapalle BC Janardhan Reddy 260 Dhone Buggana RajaReddy YSRCP
261 Pattikonda Kambalapadu Ediga Krishna Murthy TDP 262 Kodumur Mani Gandhi YSRCP 263 Yemmiganur Jayanageswar Reddy TDP 264 Mantralayam Y . Balanagi Reddy YSRCP
265 Adoni Y . Sai Prasad Reddy 266 Alur Gummanuri Jayaramulu Anantapur 267 Rayadurg K. Srinivasulu TDP 268 Uravakonda Vishweshwar Reddy YSRCP 269 Guntakal
Jitendra Goud TDP 270 Tadpatri JC Prabhakar Reddy 271 Singanamala Yamini Bala 272 Anantapur Urban V.
</item 10>

<item 11>
List of Telugu castes
Bahurupi Bandara Budabukkala Rajaka , Chakali , Vannar Dasari ( formerly engaged in Bhikshatana ) Dommara Gangiredlavaru Jangam whose traditional occupation is
begging Jogi Katipapala Korcha , Koracha Medari or Mahendra Mondivaru Mondibanda Banda Nayi - Brahmin ( Mangali , Mangala , Bhajanthri ) Vamsha Raj Pamula
Pardhi ( Mirshikari , Nirshikari ) Pambala Peddammavandlu , Devaravandlu , Yellammavandlu , Mutyalammavandlu Veeramushti ( Neetikotala ) , Veerabhadreeya
Valmiki Boya ( Boya Bedar , Kirataka Nishadi , Yellappi , Yellapu / Yellapondlu , Pedda Boya ) Talayari , Chunduvallu Gudala Kanjara - Bhatta Kinthala Kalinga ,
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga ,
</item 11>

<item 12>
Andhra Pradesh Legislative Assembly election, 2014
Chiranjeevulu TDP 132 Salur Rajanna Dora YSRCP 133 Bobbili Sujay Krishna Rangarao 134 Cheepurupalli Kimidi Mrunalini TDP 135 Gajapathinagaram Kondapalli Appala
Naidu 136 Nellimarla Narayanaswamy Naidu 137 Vizianagaram Meesala Geetha 138 Srungavarapukota Lalitha Kumari Visakhapatnam 139 Bhimili Ganta Srinivasa Rao 140
Visakhapatnam East Velagapudi Ramakrishna Babu 141 Visakhapatnam South Vasupalli Ganesh Kumar 142 Visakhapatnam North P. Vishnu Kumar Raju BJP 143 Visakhapatnam
West PVGR Naidu ( Ganababu ) TDP 144 Gajuwaka Palla Srinivasarao 145 Chodavaram KSS Raju 146 Madugula Budi .
</item 12>

<item 13>
List of Telugu castes
Overseas Development Institute . p. 12 . Jump up ^ Vaugier - Chatterjee , Anne ( 2012 ) , `` Two Dominant Castes : The Socio - political System in Andhra
Pradesh '' , in Jaffrelot , Christophe ; Kumar , Sanjay , Rise of the Plebeians ? : The Changing Face of the Indian Legislative Assemblies , Routledge , p. 280
, ISBN 978 - 1 - 136 - 51662 - 7 Jump up ^ `` Central List Of Other Backward Classes '' . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_Telugu_castes&oldid=825334364 '' Categories : Indian castes Telugu society Social groups of Andhra Pradesh
Social groups of Telangana Hidden categories : Wikipedia indefinitely semi-protected pages Talk View source Contents About Wikipedia తెలుగు Edit links This page
was last edited on 12 February 2018 , at 20 : 29 . About Wikipedia
</item 13>

<item 14>
Andhra Pradesh Legislative Assembly election, 2014
Palakollu Nimmala Rama Naidu 177 Narasapuram Bandaru Madhava Naidu 178 Bhimavaram Pulaparthy Ramanjaneyulu 179 Undi Vetukuri Shivaramaraju 180 Tanuku Arimilli
Radhakrishna 181 Tadepalligudem P Manikyala Rao BJP 182 Unguturu Ganni Veeranjaneyulu TDP 183 Denduluru Chintamaneni Prabhakar 184 Eluru Badeti Bujji 185
Gopalapuram ( SC ) Muppidi Venkateshwara Rao 186 Polavaram ( ST ) Modiyam Srinivasa Rao 187 Chintalapudi ( SC ) Peethala Sujatha Krishna 188 Tiruvuru ( SC )
Kokkilagadda Rakshana Nidhi YSRCP 189 Nuzvid Meka Pratap Apparao 190 Gannavaram Vallabhaneni Vamsimohan TDP 191 Gudivada Kodali Sri Venkateswara Rao YSRCP 192
Kaikalur Kamineni
</item 14>

<item 15>
Andhra Pradesh Legislative Assembly election, 2014
( SC ) P David raju 222 Darsi Shiddha Raghava Rao TDP 223 Parchur Y SAMBHA SIVA 224 Addanki G Ravi Kumar YSRCP 225 Chirala A Krishnamohan NP 226
Santhanuthalapadu ( SC ) Adimulapau Suresh YSRCP 227 Ongole Damacharla Janardhana Rao TDP 228 Kandukur Pothula Ramarao YSRCP 229 Kondapi ( SC ) DBV Swamy TDP
230 Markapuram Janke Venkata Reddy YSRCP 231 Giddalur Muttumula Ashok Reddy 232 Kanigiri Kadiri Babu rao TDP Nellore 233 Kavali PRATHAP KUMAR REDDY YSRCP 234
Atmakur Mekapati Gautam Reddy 235 Kovur Polamreddy srinivasulu reddy TDP 236 Nellore City P Anil Kumar Yadav YSRCP 237 Nellore Rural K Srihar Reddy 238
Sarvepalli Kakani
</item 15>

<item 16>
Andhra Pradesh Legislative Assembly election, 2014
) Banoth Madanlal YSRCP 116 Sathupalle ( SC ) Sandra Venkata Veeraiah TDP 117 Kothagudem Venkat Rao Jalagam TRS 118 Aswaraopeta Thati Venkateswarlu YSRCP 119
Bhadrachalam ( ST ) Sunnam Rajaiah CPM Andhra Pradesh ( edit ) Summary of MLAs elected to the Andhra Pradesh Legislative Assembly Parties and coalitions Seats
won Telugu Desam Party ( TDP ) 103 YSR Congress Party ( YSRCP ) 66 Bharatiya Janata Party ( BJP ) Independents ( IND ) Navodayam Party ( NPT ) Total 175 By
district ( edit ) ( show ) District Constituencies INC TDP YSRCP BJP Others Srikakulam 10 0 7 0 0 Vizianagaram 9 0 6 0 0 Visakhapatnam 15 0 11 0 East Godavari
19 0 12 5 West Godavari 15 0 14 0 0 Krishna 16 0 10 5
</item 16>

<item 17>
Andhra Pradesh Legislative Assembly election, 2014
Ramakrishna Reddy YSRCP 207 Ponnuru Dhulipalla Narendra Kumar TDP 208 Vemuru ( SC ) Ananda Babu Nakka 209 Repalle Anagani Satya Prasad 210 Tenali Rajendra
Prasad Alapati 211 Bapatla Kona RAghupati YSRCP 212 Prathipadu ( SC ) Ravella Kishore Babu TDP 213 Guntur West Venu Gopala Reddy 214 Guntur East Musthafa Shaik
YSRCP 215 Chilakaluripet Prathipati Pulla Rao TDP 216 Narasaraopet Gopireddy Srinivas Reddy YSRCP 217 Sattenapalle Kodela Siva Prasad Rao TDP 218 Vinukonda GVS
Anjaneyulu 219 Gurajala Yarapathneni Srinivasa Rao 220 Macherla Pinneli Ramakrishna Reddy YSRCP Prakasam 221 Yerragondapalem ( SC ) P David raju 222 Darsi
Shiddha Raghava
</item 17>

<item 18>
List of Telugu castes
Gopalapuram , Koyyalagudem , Buttayagudem , Chagallu Mandals of West Godavari Distt. and Devipattanam , Korukonda and Gokavaram Mandals of East Godavari
District ) Patra Sikligar Siddula Gudia / Gudiya ( confined to Srikakulam , Vizianagaram and Visakhapatnam Districts only ) Kurmi ( confined to Telangana Region
and also Krishna District only ) Budubunjala / Bhunjwa / Bhadbhunja ( confined to Hyderabad and Ranga Reddy Districts only ) Lakkamari Kapu ( confined to
Telangana Region only ) See also Scheduled Castes and Scheduled Tribes List of Scheduled Tribes in India # Andhra Pradesh References Jump up ^ Srinivasulu , K.
`` Caste , Class and Social Articulation in Andhra Pradesh : Mapping Differential Regional Trajectories '' ( PDF ) . Overseas Development Institute . p. 12 .
</item 18>

<item 19>
Andhra Pradesh Legislative Assembly election, 2014
Thota Thrimurthulu 162 Mummidivaram Daatla Subbaraju ( Buchibabu ) 163 Amalapuram Ayithabathula Ananda Rao 164 Razole Gollapalli Surya Rao 165 Gannavaram
Pulaparthy Narayana Murthy 166 Kothapeta Chirla Jaggi Reddy YSRCP 167 Mandapeta Vegulla Jogeshwara Rao TDP 168 Rajanagaram Pendhurthi Venkatesh 169 Rajahmundry
City Aakula Sathyanarayana BJP 170 Rajahmundry Rural Gorantla Buchhaiah Chowdary TDP 171 Jaggampeta Jyothula Venkata Apparao TDP 172 Rampachodavaram Vanthala
Rajeshwari West Godavari 173 Kovvur Kothapalli Samuel Jawahar TDP 174 Nidadavole Burugupalli Shesha Rao 175 Achanta Pitani Sathyanarayana 176 Palakollu Nimmala
Rama Naidu 177 Narasapuram Bandaru
</item 19>

<item 20>
Andhra Pradesh Legislative Assembly election, 2014
Prabhakar Chowdary 273 Kalyandurg Hanumatharaya Chowdari 274 Raptadu Paritala Sunitha 275 Madakasira K Eeranna 276 Hindupur Nandamuri Balakrishna 277 Penukonda
BK Partha Sarathi 278 Puttaparthi Palle Raghunatha Reddy 279 Dharmavaram Suryanarayana 280 Kadiri Chand Basha Chittoor 281 Thamballapalle G. Shankar Yadav TDP
282 Pileru Chinthala Ramachandra Reddy YSRCP 283 Madanapalle D Thippa Reddy 284 Punganur P Ramachandra Reddy 285 Chandragiri C Bhaskar Reddy 286 Tirupati
Mannuru Suguna TDP 287 Srikalahasti Bojjala Gopala Krishna Reddy 288 Satyavedu Talari Aditya 289 Nagari R.K.
</item 20>
=== END ITEM id=9f41d937c6e51d75 ===

=== ITEM id=aff31f10347633bb ===
Gold sentences and facts:
Sentence 0: Ralph Foster Smart {'1': ", '2': ", '3': ", '4': "} (27 August 1908 – 12 February 2001) was a film and television producer, director, and writer, born in England to Australian parents.
  Fact 0.0: Ralph Foster Smart was born on 27 August 1908.
  Fact 0.1: Ralph Foster Smart died on 12 February 2001.
  Fact 0.2: Ralph Foster Smart was a film producer.
  Fact 0.3: Ralph Foster Smart was a television producer.
  Fact 0.4: Ralph Foster Smart was a director.
  Fact 0.5: Ralph Foster Smart was a writer.
  Fact 0.6: Ralph Foster Smart was born in England.
  Fact 0.7: Ralph Foster Smart's parents were Australian.
Sentence 1: Randolph Severn "Trey" Parker III (born October 19, 1969) is an American actor, animator, writer, director, producer, singer, and songwriter.
  Fact 1.0: Randolph Severn 'Trey' Parker III was born on October 19, 1969.
  Fact 1.1: Randolph Severn 'Trey' Parker III is an American actor.
  Fact 1.2: Randolph Severn 'Trey' Parker III is an animator.
  Fact 1.3: Randolph Severn 'Trey' Parker III is a writer.
  Fact 1.4: Randolph Severn 'Trey' Parker III is a director.
  Fact 1.5: Randolph Severn 'Trey' Parker III is a producer.
  Fact 1.6: Randolph Severn 'Trey' Parker III is a singer.
  Fact 1.7: Randolph Severn 'Trey' Parker III is a songwriter.

Retrieved items:
<item 1>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 1>

<item 2>
Dennis Fimple
Dennis Clarke Fimple (November 11, 1940 – August 23, 2002) was an American character actor.

 He appeared in a variety of TV shows including "Here Come the Brides", "Petticoat Junction", "Matt Houston", "M*A*S*H", "Centennial", "Simon & Simon", "Sledge
Hammer!

", "Knight Rider", "Quantum Leap" and "ER".

 He also had roles in films such as "Truck Stop Women" (1974), "The Apple Dumpling Gang" (1975), "Mackintosh and T.J." (1975), "Stay Hungry" (1976), "King Kong"
(1976), "The Shadow of Chikara" (1977), "Goin' South" (1978), "The Wild Women of Chastity Gulch" (1982) and "Maverick" (1994), and shared the lead in
"Bootleggers" (1974) and "Creature from Black Lake" (1976).
</item 2>

<item 3>
Robert Lopez
Robert Lopez (born February 23, 1975) is an American songwriter of musicals, best known for co-creating "The Book of Mormon" and "Avenue Q", and for composing
the songs featured in the Disney animated film "Frozen".

 He is the youngest of only twelve people who have won an Emmy, a Grammy, an Oscar and a Tony Award, and the quickest (10 years) to win all four.
</item 3>

<item 4>
Friends of the People
Friends of the People is an American sketch comedy television series.

 It was slated to premiere on TruTV in summer 2014, but was pushed to October 28, 2014, as part of the network's shift in their programming direction.

 Many of the cast members (Jennifer Bartels, Jermaine Fowler, and Lil Rel Howery) were originally reported to be cast members of a planned revival of In Living
Color which never materialized.

 The show's first season consists of 10 episodes.

 This makes it the network's first sketch comedy show.

 The series holds a TV-14 rating, though select episodes are rated TV-MA--also a first for the truTV network.
</item 4>

<item 5>
Trey Parker
Randolph Severn "Trey" Parker III (born October 19, 1969) is an American actor, animator, writer, director, producer, singer, and songwriter.

 He is known for co-creating "South Park" (1997–present) along with his creative partner Matt Stone, as well as co-writing and co-directing the Tony
Award-winning musical "The Book of Mormon" (2011).

 Parker was interested in film and music as a child, and attended the University of Colorado, Boulder following high school, where he met Stone.

 The two collaborated on various short films, and starred in a feature-length musical, titled "Cannibal!

 The Musical" (1993).
</item 5>

<item 6>
Jimmy Tatro
James Richard Tatro (born February 16, 1992) is an American actor, comedian, writer and YouTube personality.

 He is the creator and star of the YouTube channel "LifeAccordingToJimmy", which has about 2.7 million subscribers and over 440 million video views.

 Tatro writes, produces and directs each of his video sketches with his friend, Christian A. Pierce.

 Tatro has appeared in "Divergent", "Grown Ups 2", "22 Jump Street" and "", and will appear in the film "Camp Manna" alongside Gary Busey, set to be released in
2017.

 He is also starring in the true-crime satire, "American Vandal", in which he plays Dylan Maxwell, the accused vandal.

 He will also appear in the movie, Action No. 1, a film about a group of people who attempt to steal the first comic book with Superman off the actor Nicholas
Cage.
</item 6>

<item 7>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 7>

<item 8>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 8>

<item 9>
Ralph Smart
Ralph Foster Smart {'1': ", '2': ", '3': ", '4': "} (27 August 1908 – 12 February 2001) was a film and television producer, director, and writer, born in
England to Australian parents.
</item 9>

<item 10>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 10>

<item 11>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 11>

<item 12>
Curtain Up
Curtain Up is a 1952 British film directed by Ralph Smart, written by Jack Davies and Michael Pertwee.

 It is based on the play "On Monday Next" by Philip King.
</item 12>

<item 13>
Marty Belafsky
Marty Belafsky (born September 19, 1975) is an American actor/comedian born in Los Angeles, California.

 He began acting professionally at age 13 and was soon cast as Louis Plumb on the short-lived NBC series "Hull High".

 Shortly thereafter, Belafsky landed the role of Crutchy in the Disney musical film, "Newsies".

 He continued acting through his teens, making appearances in such television shows as "The Wonder Years", "Great Scott" and "Step By Step" and the film
"Wrestling Ernest Hemingway".

 Belafsky also voiced Kent Swanson in the video game series "Dead Rising" released in 2006.
</item 13>

<item 14>
Everett Greenbaum
Everett Greenbaum (December 20, 1919 – July 11, 1999) was an American television and film writer and actor who contributed to such shows as "The Andy Griffith
Show" (24 Episodes), "M*A*S*H" (35 Episodes), "Love American Style", "The Real McCoys" (32 Episodes), "Sanford and Son", and "The George Gobel Show".

 Greenbaum was a co-creator with Jim Fritzell of "Mister Peepers" an important early television show which starred Wally Cox.

 He wrote the Hollywood feature film "Good Neighbor Sam", as well as a series of films starring Don Knotts that included "The Shakiest Gun in the West", "The
Reluctant Astronaut", and "The Ghost and Mr. Chicken".
</item 14>

<item 15>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 15>

<item 16>
Bill Barretta
William Paul "Bill" Barretta (born June 19, 1964) is an American puppeteer and producer who has been performing with The Muppets since 1991, when he puppeteered
the body of Sinclair family patriarch, Earl Sinclair on "Dinosaurs".

 He later developed several new characters on "Muppets Tonight", including Pepe the King Prawn, Johnny Fiama, Big Mean Carl and Bobo the Bear.

 Along with having his own Muppet characters, Barretta has taken over several of Jim Henson's roles, such as Dr. Teeth, Rowlf the Dog, Mahna Mahna and Swedish
Chef, and briefly took over Jerry Nelson's role of Lew Zealand.

 His film debut as a principal puppeteer was in 1996's "Muppet Treasure Island" as Clueless Morgan.

 In addition, Barretta has produced two of the Muppets' television films, "It's a Very Merry Muppet Christmas Movie" (2002) and "The Muppets' Wizard of Oz"
(2005).

 Barretta also provides additional voices on "Kim Possible".
</item 16>

<item 17>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 17>

<item 18>
Rosie O'Donnell
Roseann O'Donnell (born March 21, 1962) is an American comedian, actress, author, and television personality.

 She has been a magazine editor and continues to be a celebrity blogger, a lesbian rights activist, a television producer, and a collaborative partner in the
LGBT family vacation company, R Family Vacations.
</item 18>

<item 19>
Jerry Beck
Peabody and Sherman", DreamWorks' "Madagascar", and "Bee Movie".

 Beck is also an entertainment industry consultant for TV and home entertainment productions and releases related to classic cartoons and operates the blog
"Cartoon Research."

 He appears frequently as a documentary subject and audio commentator on releases of A&E's "Cartoons Go to War" as well as DVD collections of "Looney Tunes",
"Popeye the Sailor", and "Woody Woodpecker" cartoons, on which he serves as consultant and curator.
</item 19>

<item 20>
Bush Christmas (1947 film)
Bush Christmas is a 1947 Australian–British comedy film directed by Ralph Smart and starring Chips Rafferty.

 It was one of the first movies from Children's Entertainment Films, later the Children's Film Foundation.
</item 20>
=== END ITEM id=aff31f10347633bb ===

=== ITEM id=276932c0b4df9854 ===
Gold sentences and facts:
Sentence 0: Batman is a 1989 American superhero film directed by Tim Burton and produced by Jon Peters and Peter Guber, based on the DC Comics character of the same name.
  Fact 0.0: Batman is a 1989 American superhero film.
  Fact 0.1: Batman was directed by Tim Burton.
  Fact 0.2: Batman was produced by Jon Peters and Peter Guber.
  Fact 0.3: Batman is based on the DC Comics character of the same name.
Sentence 1:  He is Chairman and CEO of Mandalay Entertainment.
  Fact 1.0: The person referred to as 'he' is Chairman of Mandalay Entertainment.
  Fact 1.1: The person referred to as 'he' is CEO of Mandalay Entertainment.

Retrieved items:
<item 1>
Batman (1989 film)
Batman is a 1989 American superhero film directed by Tim Burton and produced by Jon Peters and Peter Guber, based on the DC Comics character of the same name.

 It is the first installment of Warner Bros.' initial "Batman" film series.

 The film stars Michael Keaton as Bruce Wayne/Batman and Jack Nicholson as The Joker, alongside Kim Basinger, Robert Wuhl, Pat Hingle, Billy Dee Williams,
Michael Gough and Jack Palance.

 The film takes place early in the title character's war on crime, and depicts a battle with his arch-nemesis the Joker.
</item 1>

<item 2>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 2>

<item 3>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 3>

<item 4>
Crazy for You (Madonna song)
"Crazy for You" is a song by American singer Madonna from the soundtrack album to the 1985 film "Vision Quest".

 It was released on March 2, 1985 by Geffen Records as the first single from the soundtrack.

 The song appears remixed on the greatest hits compilation "The Immaculate Collection" (1990) and was re-released on February 24, 1991 by Sire Records to
promote the album.

 The song was also included on the ballads compilation "Something to Remember" (1995) and the greatest hits compilation "Celebration" (2009).

 Producers Jon Peters and Peter Guber, along with music director Phil Ramone, decided to use Madonna after listening to her previous recordings, employing John
Bettis and Jon Lind to write the song.

 After reading the script of the film, Bettis and Lind wrote the song about the situation in which the lead characters meet at a nightclub.

 Initial recording sessions did not impress Bettis and Lind, and they felt that "Crazy for You" would be dropped from the soundtrack.

 However, a new version was recorded to their liking.
</item 4>

<item 5>
Peter Guber
Howard Peter Guber (born March 1, 1942) is an executive, entrepreneur, educator, and author.

 He is Chairman and CEO of Mandalay Entertainment.

 Guber's most recent films from Mandalay Entertainment include "The Kids Are All Right", "Soul Surfer", and "Bernie".

 He has also produced "Batman", "The Witches of Eastwick", and "Flashdance."

 Guber's films have earned over $3 billion worldwide and 50 Academy Award nominations.
</item 5>

<item 6>
The Man Who Falls
"The Man Who Falls" is a 1989 comic book story by Dennis O'Neil and Dick Giordano.

 It is an overview of Bruce Wayne's early life, including his parents' murder, his time spent traveling and training throughout the world, and his return to
Gotham City to become Batman.

 Sixteen years later, the story became the structural basis for "Batman Begins", which rebooted the Batman film franchise in 2005.
</item 6>

<item 7>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman.

 Directed by Zack Snyder and distributed by Warner Bros.

 Pictures, the film is the second installment in the DC Extended Universe (DCEU) following 2013's "Man of Steel".

 It was written by Chris Terrio and David S. Goyer, and features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane
Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter and Gal Gadot.

 "Batman v Superman: Dawn of Justice" is the first live-action film to feature Batman and Superman together, as well as the first live-action cinematic
portrayal of Wonder Woman, Aquaman, Flash and Cyborg.

 In the film, criminal mastermind Lex Luthor manipulates Batman into a preemptive battle with Superman, whom Luthor is obsessed with defeating.
</item 7>

<item 8>
Christopher Nolan
Christopher Edward Nolan ( ; born 30 July 1970) is an English-American film director, producer, and screenwriter.

 He is one of the highest-grossing directors in history, and among the most successful and acclaimed filmmakers of the 21st century.
</item 8>

<item 9>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 9>

<item 10>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 10>

<item 11>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 11>

<item 12>
Batman vs. Two-Face
Batman vs. Two-Face is an upcoming 2017 American animated direct-to-video superhero film produced by Warner Bros.

 Animation and distributed by Warner Bros.

 Home Entertainment.

 It is a sequel to "".

 It will premiere at the New York Comic Con on October 8, 2017 and will be followed by a digital release on October 10, 2017 and on DVD and Blu-ray on October
17, 2017.

 Based on the 1960s "Batman" TV series, the film stars Adam West (in his final role before his death), Burt Ward and Julie Newmar reprising their roles of
Batman, Robin and Catwoman from the series.

 The film will show a tribute to the late Adam West.

 This could also be the final time Warner Bros.

 Animation would make a 1960s Batman film.
</item 12>

<item 13>
Superman IV: The Quest for Peace
Superman IV: The Quest for Peace is a 1987 American superhero film directed by Sidney J. Furie, based on the DC Comics character Superman.

 It is the fourth and final film in the original "Superman" film series, and the first film in that series not to be produced by Alexander and Ilya Salkind, but
rather by Golan-Globus' Cannon Films, in association with Warner Bros. Gene Hackman returned as Lex Luthor, who creates an evil solar-powered version of
Superman called Nuclear Man.
</item 13>

<item 14>
Batman (album)
Batman is the eleventh studio album by American recording artist Prince and the soundtrack album to the 1989 film "Batman".

 It was released on June 20, 1989 by Warner Bros.

 Records.

 As a Warner Bros. stablemate, Prince's involvement in the soundtrack was designed to leverage the media company's contract-bound talent as well as fulfill the
artist's need for a commercial (if not critical) revival.

 The result was yet another multi-platinum successful cross-media enterprise by Warner Bros., in the vein of "Purple Rain".

 The album was No. 1 on the "Billboard" albums chart for six consecutive weeks.

 It has sold over eleven million copies worldwide.

 In 2016, film critic Matt Zoller Seitz praised Prince's songs and music videos for "Batman", more so than the film itself, stating that his songs "suggest a
goofy, perverse, sensuous, somewhat introverted Batman film that so far we've never gotten from anyone", and arguing that Prince's music videos "are more
psychologically perceptive than any of the Batman films."
</item 14>

<item 15>
Batman Forever (disambiguation)
Batman Forever is a 1995 film in the Batman film series.
</item 15>

<item 16>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 16>

<item 17>
Batman: Return of the Joker
Batman: Return of the Joker, known in Japan as Dynamite Batman (ダイナマイトバットマン , Dainamaito Battoman ) , is a 1991 platform video game, the follow-up to Sunsoft's
on the Nintendo Entertainment System.

 Unlike that game, which was based on the 1989 Batman film directed by Tim Burton, "Return of the Joker" is entirely self-contained and based more on the modern
comic book iteration of Batman.

 However, Batman mans the Batmobile from the 1989 film.

 A remake of "Return of the Joker", titled Batman: Revenge of the Joker, was released on the Sega Genesis by Ringler Studios in 1992.

 A Super NES version of "Revenge of the Joker" was in development, but never released.
</item 17>

<item 18>
God Loves, Man Kills (album)
God Loves, Man Kills was One King Down's second release but first full-length album.

 It was released on December 8, 1998, through Equal Vision Records.

 Featuring new singer Jon Peters (who would eventually be replaced by original One King Down vocalist, Rob Fusco, this record saw One King Down attempt to merge
funk and skiffle into their sound.

 The results received mixed reactions.
</item 18>

<item 19>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 19>

<item 20>
Batman (score)
Batman: Original Motion Picture Score is the score album for the 1989 film "Batman" by Danny Elfman.

 According to the "Batman" DVD Special Edition, Elfman said that producer Jon Peters was not sure about him as a composer until Tim Burton made him play the
main titles.

 Elfman admitted he was stunned when Peters announced that the score would be released on its own album, as releasing a separate score album for a film was
something that was rarely done in the 1980s.

 Elfman's "The Batman Theme" went on to become an iconic piece.

 It served as the basis for the theme music of "", which premiered in 1992, although this was later changed.

 Some parts of the Elfman score are also heard in "", "" and "".

 Parts are also played in the queue, and on the station platform of Batman the Ride at various Six Flags theme parks.
</item 20>
=== END ITEM id=276932c0b4df9854 ===
