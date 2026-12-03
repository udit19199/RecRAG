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

This file has 2 items.

=== ITEM id=de391247db70760e ===
Gold sentences and facts:
Sentence 0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
  Fact 0.0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute.
  Fact 0.1: The National Human Genome Research Institute is at the NIH main campus in Bethesda, MD.
Sentence 1: The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in both adults and children.
  Fact 1.0: The Office of Science Education (OSE) is part of the United States National Institutes of Health.
  Fact 1.1: The OSE plans a comprehensive science education program.
  Fact 1.2: The OSE develops a comprehensive science education program.
  Fact 1.3: The OSE coordinates a comprehensive science education program.
  Fact 1.4: The science education program strengthens and enhances efforts of the NIH to attract young people to biomedical and behavioral science careers.
  Fact 1.5: The science education program aims to improve science literacy in both adults and children.

Retrieved items:
<item 1>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 1>

<item 2>
Journal of Theoretical Biology
The journal was established in 1961. Its founding editor-in-chief was English biologist James F. Danielli, who remained editor until his death in 1984. Other
notable founding members of the Editorial Board included Melvin Calvin, Barry Commoner, Christian De Duve, Daniel Mazia, Jacques Monod, Conrad Waddington, and
John Zachary Young. The "Journal of Theoretical Biology" is published by Elsevier and, , the editors-in-chief are Denise Kirschner (University of Michigan
Medical School), Yoh Iwasa (Kyushu University), and Lewis Wolpert (University College London). According to the "Journal Citation Reports", the journal has a
2015 impact factor of 2.049.
</item 2>

<item 3>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 3>

<item 4>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 4>

<item 5>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 5>

<item 6>
Refugee Act
Coordinator for Refugee Affairs and the Office of Refugee Resettlement. Most important, it established explicit procedures on how to deal with refugees in the
U.S. by creating a uniform and effective resettlement and absorption policy.
</item 6>

<item 7>
Questioned document examination
The American Society for Testing and Materials, International (ASTM) publishes standards for many methods and procedures used by FDEs. E30. 02 was the ASTM
subcomittee for Questioned Documents. These guides were under the jurisdiction of ASTM Committee E30 on Forensic Sciences and the direct responsibility of
Subcommittee E30. 02 on Questioned Documents. The ASTM Questioned Document Section has been disbanded.
</item 7>

<item 8>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 8>

<item 9>
JAXA
On 1 October 2003, three organizations were merged to form the new JAXA: Japan's Institute of Space and Astronautical Science (ISAS), the National Aerospace
Laboratory of Japan (NAL), and National Space Development Agency of Japan (NASDA). JAXA was formed as an Independent Administrative Institution administered by
the Ministry of Education, Culture, Sports, Science and Technology (MEXT) and the Ministry of Internal Affairs and Communications (MIC).Before the merger, ISAS
was responsible for space and planetary research, while NAL was focused on aviation research. NASDA, which was founded on 1 October 1969, had developed rockets,
satellites, and also built the Japanese Experiment Module. The old NASDA headquarters were located at the current site of the Tanegashima Space Center, on
Tanegashima Island, 115 kilometers south of Kyūshū. NASDA also trained Japanese astronauts, who flew with the US Space Shuttles.The Basic Space Law was passed
in 2008, and the jurisdictional authority of JAXA moved from MEXT to the Strategic Headquarters for Space Development (SHSD) in the Cabinet, led by the Prime
Minister.
</item 9>

<item 10>
New York City
The FDNY headquarters is located at 9 MetroTech Center in Downtown Brooklyn, and the FDNY Fire Academy is located on Randalls Island. There are three Bureau of
Fire Communications alarm offices which receive and dispatch alarms to appropriate units. One office, at 11 Metrotech Center in Brooklyn, houses
Manhattan/Citywide, Brooklyn, and Staten Island Fire Communications. The Bronx and Queens offices are in separate buildings.
</item 10>

<item 11>
Kansas City Symphony
The Kansas City Symphony (KCS) is a United States symphony orchestra based in Kansas City, Missouri. The current music director is conductor Michael Stern. The
Symphony performs at the Kauffman Center for the Performing Arts, located at 1601 Broadway Boulevard.
</item 11>

<item 12>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 12>

<item 13>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 13>

<item 14>
United States Snooker Association
The United States Snooker Association (USSA) is the internationally recognized governing body of the sport of snooker in the United States, with its current
headquarters registered in Berkeley, California.
</item 14>

<item 15>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 15>

<item 16>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 16>

<item 17>
National Archives and Records Administration
On June 18, 2009, the National Archives announced the launching of a YouTube channel "to showcase popular archived films, inform the public about upcoming
events around the country, and bring National Archives exhibits to the people." Also in 2009, the National Archives launched a Flickr photostream to share
portions of its photographic holdings with the general public. A new teaching with documents website premiered in 2010 and was developed by the education team.
The website features 3,000 documents, images, and recordings from the holdings of the Archives. The site also features lesson plans and tools for creating new
classroom activities and lessons.
</item 17>

<item 18>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 18>

<item 19>
Age of Enlightenment
Scientific academies and societies grew out of the Scientific Revolution as the creators of scientific knowledge in contrast to the scholasticism of the
university. During the Enlightenment, some societies created or retained links to universities. However, contemporary sources distinguished universities from
scientific societies by claiming that the university's utility was in the transmission of knowledge, while societies functioned to create knowledge. As the role
of universities in institutionalized science began to diminish, learned societies became the cornerstone of organized science. Official scientific societies
were chartered by the state in order to provide technical expertise. Most societies were granted permission to oversee their own publications, control the
election of new members, and the administration of the society. After 1700, a tremendous number of official academies and societies were founded in Europe, and
by 1789 there were over seventy official scientific societies. In reference to this growth, Bernard de Fontenelle coined the term "the Age of Academies" to
describe the 18th century.
</item 19>

<item 20>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 20>

<item 21>
Bioscience Horizons
Bioscience Horizons is an online scientific journal which publishes bioscience research. The journal has two aims: a) to publish high-quality research from
students, both undergraduate and Masters. b) to enable student authors to directly experience the process of academic publication, as corresponding authors. In
2014, the journal went international, attracting high-quality manuscript submissions from all over the world. Academic reviewers, who are experts in their
fields, assess manuscripts as rigorously as they would for other journals. "Bioscience Horizons" is published by a consortium of UK universities in partnership
with Oxford University Press and was established in 2008.
</item 21>

<item 22>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 22>

<item 23>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 23>

<item 24>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 24>

<item 25>
James A. Farley Building
The James A. Farley Building is the main United States Postal Service building in New York City. It is located in Midtown Manhattan and was built along with the
original Pennsylvania Station in 1912. The building is famous for bearing the United States Postal Service creed: "Neither snow nor rain nor heat nor gloom of
night stays these couriers from the swift completion of their appointed rounds."
</item 25>

<item 26>
United States Army
The army is led by a civilian Secretary of the Army, who has the statutory authority to conduct all the affairs of the army under the authority, direction and
control of the Secretary of Defense. The Chief of Staff of the Army, who is the highest-ranked military officer in the army, serves as the principal military
adviser and executive agent for the Secretary of the Army, i.e., its service chief; and as a member of the Joint Chiefs of Staff, a body composed of the service
chiefs from each of the four military services belonging to the Department of Defense who advise the President of the United States, the Secretary of Defense,
and the National Security Council on operational military matters, under the guidance of the Chairman and Vice Chairman of the Joint Chiefs of Staff. In 1986,
the Goldwater–Nichols Act mandated that operational control of the services follows a chain of command from the President to the Secretary of Defense directly
to the unified combatant commanders, who have control of all armed forces units in their geographic or function area of responsibility. Thus, the secretaries of
the military departments (and their respective service chiefs underneath them) only have the responsibility to organize, train and equip their service
components.
</item 26>

<item 27>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 27>

<item 28>
Washington University in St. Louis
Washington University School of Law offers joint-degree programs with the Olin Business School, the Graduate School of Arts and Sciences, the School of
Medicine, and the School of Social Work. It also offers an LLM in Intellectual Property and Technology Law, an LLM in Taxation, an LLM in US Law for Foreign
Lawyers, a Master of Juridical Studies (MJS), and a Juris Scientiae Doctoris (JSD). The law school offers 3 semesters of courses in the Spring, Summer, and
Fall, and requires at least 85 hours of coursework for the JD.
</item 28>

<item 29>
Internet Society
The Internet Society (ISOC) is an American nonprofit organization founded in 1992 to provide leadership in Internet-related standards, education, access, and
policy. Its mission is "to promote the open development, evolution and use of the Internet for the benefit of all people throughout the world".
</item 29>

<item 30>
Imperial College London
The Royal School of Mines was established by Sir Henry de la Beche in 1851, developing from the Museum of Economic Geology, a collection of minerals, maps and
mining equipment. He created a school which laid the foundations for the teaching of science in the country, and which has its legacy today at Imperial. Prince
Albert was a patron and supporter of the later developments in science teaching, which led to the Royal College of Chemistry becoming part of the Royal School
of Mines, to the creation of the Royal College of Science and eventually to these institutions becoming part of his plan for South Kensington being an
educational region.
</item 30>

<item 31>
CDC SCOPE
SCOPE, an acronym for Supervisory Control Of Program Execution, was the name used by the Control Data Corporation for a number of operating system projects in
the 1960s.
</item 31>

<item 32>
Martha Graham Center of Contemporary Dance
Martha Graham Center of Contemporary Dance is located in New York City and is the headquarters to the Martha Graham School of Contemporary Dance and the Martha
Graham Dance Company, which is the oldest continually performing dance company in the world. The School is focused on teaching Graham's technique; some of its
faculty were trained by Graham herself.
</item 32>

<item 33>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 33>

<item 34>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 34>

<item 35>
Emergency Management Institute
The Emergency Management Institute (EMI) of the United States Federal Emergency Management Agency serves as the national focal point for the development and
delivery of emergency management training to enhance the capabilities of state, territorial, local, and tribal government officials; volunteer organizations;
FEMA's disaster workforce; other Federal agencies; and the public and private sectors to minimize the impact of disasters and emergencies on the American
public. EMI curricula are structured to meet the needs of this diverse audience with an emphasis on separate organizations working together in all-hazards
emergencies to save lives and protect property. Particular emphasis is placed on governing doctrine such as the National Response Framework (NRF), National
Incident Management System (NIMS), and the National Preparedness Guidelines. EMI is fully accredited by the International Association for Continuing Education
and Training (IACET) and the American Council on Education (ACE). The instruction is based upon the principles of Emergency Management and instructional systems
design, which create a framework within whole communities to reduce vulnerability to hazards and to cope with disasters.
</item 35>

<item 36>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 36>

<item 37>
Public Health Agency of Canada
The Public Health Agency of Canada (French: Agence de la santé publique du Canada) is an agency of the Government of Canada that is responsible for public
health, emergency preparedness, and response and infectious and chronic disease control and prevention. It was formed by Order in Council in 2004 and
subsequently by legislation that came into force December 15, 2006 and it is member of the Federal Health Portfolio (along with Health Canada, the Canadian
Institute of Health Research, and other organizations).
</item 37>

<item 38>
The Journal of Life Sciences
The Journal of Life Sciences is a full-color bimonthly American magazine and daily website published in San Francisco since May 2007. Owned by Burrill & Company
and the California Healthcare Institute , TJOLS reports on how developments in the life sciences affect society, business, and policy.
</item 38>

<item 39>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 39>

<item 40>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 40>

<item 41>
Reed Wickner
Reed Wickner graduated from Cornell University with a B.A. degree in 1962. He then went to medical school at Georgetown University and received his M.D. degree
in 1966. He is a member of the National Academy of Sciences (NAS), the American Academy of Arts and Sciences [(AAAS)], and the American Academy of Microbiology,
and has been a fellow of the American Association for the Advancement of Science. He is (as of 2012) Chief of the Laboratory of Biochemistry and Genetics at the
National Institute of Diabetes & Digestive & Kidney Diseases, part of the National Institutes of Health. His research interests pertain to prions and amyloid
diseases.
</item 41>

<item 42>
Hertfordshire Fire and Rescue Service
The Service Headquarters is located in Hertford whilst the Training and Development Centre and Fire Control Centre are located in Stevenage. It is administered
by a Fire Authority which is an internal part of Hertfordshire County Council. The Chief Fire Officer is Darryl Keen, assisted by Deputy Chief Fire Officer
Chris Bigland.
</item 42>

<item 43>
International Commission on Stratigraphy
It is a subordinate body of the International Union of Geological Sciences—of which it is the largest body within the organisation—and of which it is
essentially a permanent working subcommittee that meets far more regularly than the quadrennial meetings scheduled by the IUGS, when it meets as a congress or
membership of the whole.
</item 43>

<item 44>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 44>

<item 45>
Government Statistical Service
The Government Statistical Service (GSS) is the community of all civil servants who work in the collection, production and communication of UK official
statistics. It includes not only statisticians, but also economists, social researchers, IT professionals, and secretarial and clerical staff. Members of the
GSS work in the Office for National Statistics, most UK Government departments, and the devolved administrations. The GSS publishes around 2,000 sets of
statistics each year, as well as providing professional advice and
</item 45>

<item 46>
Programme for International Student Assessment
The Programme for International Student Assessment (PISA) is a worldwide study by the Organisation for Economic Co-operation and Development (OECD) in member
and non-member nations of 15 - year - old school pupils' scholastic performance on mathematics, science, and reading. It was first performed in 2000 and then
repeated every three years. Its aim is to provide comparable data with a view to enabling countries to improve their education policies and outcomes. It
measures problem solving and cognition in daily life.
</item 46>

<item 47>
Executive Order 12148
Executive Order 12148 was an executive order enacted by President Jimmy Carter on July 20, 1979 to transfer and reassign duties to the newly formed agency,
known as the Federal Emergency Management Agency (FEMA), created by Executive Order 12127. The order combined several federal agencies tasked with emergency
preparedness and civil defense spread across the executive departments into a unified entity that was established as an independent agency, free of Cabinet
interference, with authority as the lead federal agency in a presidentially-declared disaster.
</item 47>

<item 48>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 48>

<item 49>
JAXA
In 2016, the National Space Policy Secretariat (NSPS) was set up the Cabinet.In 2012, new legislation extended JAXA's remit from peaceful purposes only to
include some military space development, such as missile early warning systems. Political control of JAXA passed from MEXT to the Prime Minister's Cabinet
Office through a new Space Strategy Office.
</item 49>

<item 50>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 50>

<item 51>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 51>

<item 52>
The Astronomical Journal
The Astronomical Journal (often abbreviated "AJ" in scientific papers and references) is a peer-reviewed monthly scientific journal owned by the American
Astronomical Society and currently published by IOP Publishing. It is one of the premier journals for astronomy in the world. Until 2008, the journal was
published by the University of Chicago Press on behalf of the American Astronomical Society. The reasons for the change were given by the society as the desire
of the University of Chicago Press to revise its financial arrangement and their plans to change from the particular software that had been developed in-house.
The other two publications of the society, the "Astrophysical Journal" and its supplement series, followed in January 2009.
</item 52>

<item 53>
Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is
ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings
positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the
UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research,
computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is
also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
</item 53>

<item 54>
Office of Innovation and Improvement
The Office of Innovation and Improvement (OII) is responsible for managing innovation grants and policy for the United States Department of Education.
</item 54>

<item 55>
Education
Informal learning is one of three forms of learning defined by the Organisation for Economic Co-operation and Development (OECD). Informal learning occurs in a
variety of places, such as at home, work, and through daily interactions and shared relationships among members of society. For many learners this includes
language acquisition, cultural norms and manners. Informal learning for young people is an ongoing process that also occurs in a variety of places, such as out
of school time, in youth programs at community centers and media labs.
</item 55>

<item 56>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 56>

<item 57>
Eton College
Not all boys who pass the College election examination choose to become King's Scholars. If they choose instead to belong to one of the 24 Oppidan Houses, they
are known as Oppidan Scholars. Oppidan scholarships may also be awarded for consistently performing with distinction in School and external examinations. To
gain an Oppidan Scholarship, a boy must have either three distinctions in a row or four throughout his career. Within the school, an Oppidan Scholar is entitled
to use the letters OS after his name.
</item 57>

<item 58>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 58>

<item 59>
United States Environmental Protection Agency
The United States Environmental Protection Agency (EPA or sometimes U.S. EPA) is an agency of the federal government of the United States which was created for
the purpose of protecting human health and the environment by writing and enforcing regulations based on laws passed by Congress. President Richard Nixon
proposed the establishment of EPA and it began operation on December 2, 1970, after Nixon signed an executive order. The order establishing the EPA was ratified
by committee hearings in the House and Senate. The agency is led by its Administrator, who is appointed by the President and approved by Congress. The current
Administrator is Scott Pruitt. The EPA is not a Cabinet department, but the Administrator is normally given cabinet rank.
</item 59>

<item 60>
The Pentagon
The Pentagon is the headquarters of the United States Department of Defense, located in Arlington County, Virginia, across the Potomac River from Washington,
D.C. As a symbol of the U.S. military, The Pentagon is often used metonymically to refer to the U.S. Department of Defense.
</item 60>

<item 61>
United States Department of Homeland Security
Customs and Border Protection Federal Emergency Management Agency U.S. Immigration and Customs Enforcement Transportation Security Administration United States
Coast Guard National Protection and Programs Directorate United States Secret Service Federal Law Enforcement Training Center Citizenship & Immigration Services
Ombudsmen Domestic Nuclear Detection Office Management Directorate Office for Civil Rights & Civil Liberties Office of General Counsel Office of Health Affairs
Office of Intelligence & Analysis Office of Legislative Affairs Office of Operations Coordination Office of Partnership & Engagement Office of Policy Office of
Public Affairs Office of the Inspector General Privacy Office Science & Technology Directorate Website www.dhs.gov ``The DHS March ''
</item 61>

<item 62>
United States Copyright Office
The United States Copyright Office (sometimes abbreviated USCO), a part of the Library of Congress, is the official U.S. government body that maintains records
of copyright registration in the United States including a Copyright Catalog. It is used by copyright title searchers who are attempting to clear a chain of
title for copyrighted works.
</item 62>

<item 63>
United States Postal Service
The United States Postal Service (USPS; also known as the Post Office, U.S. Mail, or Postal Service) is an independent agency of the United States federal
government responsible for providing postal service in the United States, including its insular areas and associated states. It is one of the few government
agencies explicitly authorized by the United States Constitution.
</item 63>

<item 64>
United States Air Force
Command and control is "the exercise of authority and direction by a properly designated commander over assigned and attached forces in the accomplishment of
the mission. Command and control functions are performed through an arrangement of personnel, equipment, communications, facilities, and procedures employed by
a commander in planning, directing, coordinating, and controlling forces and operations in the accomplishment of the mission" (JP 1-02). This core function
includes all of the C2-related capabilities and activities associated with air, space, cyberspace, nuclear, and agile combat support operations to achieve
strategic, operational, and tactical objectives.
</item 64>

<item 65>
Boston
The Boston Public Schools enrolls 57,000 students attending 145 schools, including the renowned Boston Latin Academy, John D. O'Bryant School of Math & Science,
and Boston Latin School. The Boston Latin School, established 1635, is the oldest public high school in the US; Boston also operates the United States' second
oldest public high school, and its oldest public elementary school. The system's students are 40% Hispanic or Latino, 35% Black or African American, 13% White,
and 9% Asian. There are private, parochial, and charter schools as well, and approximately 3,300 minority students attend participating suburban schools through
the Metropolitan Educational Opportunity Council.
</item 65>

<item 66>
Nanjing
Nanjing has been the educational centre in southern China for more than 1700 years. There are 75 institutions of higher learning till 2013. The number of
National key laboratories, National key disciplines and the academicians of Chinese Academy of Sciences and Chinese Academy of Engineering all rank third in the
nation. It boasts some of the most prominent educational institutions in the region, some of which are listed as follows:
</item 66>

<item 67>
Nonprofit organization
The board of directors has ultimate control over the organization, but typically an executive director is hired. In some cases, the board is elected by a
membership, but commonly, the board of directors is self-perpetuating. In these "board-only" organizations, board members nominate new members and vote on their
fellow directors nominations. Part VI, section A, question 7a of the Form 990 asks "members, stockholders, or other persons who had the power to elect or
appoint one or more members of the governing body?".
</item 67>

<item 68>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 68>

<item 69>
Kansas Academy of Mathematics and Science
The Kansas Academy of Mathematics and Science (KAMS) is a two-year, residential, early-entrance-to-college program for U.S. high school juniors and seniors who
are academically talented in the areas of mathematics and science. Located on the Fort Hays State University campus in Hays, Kansas, students concurrently
complete their last two years of high school while earning over 60 college credits.
</item 69>

<item 70>
Central Intelligence Agency
On 18 June 1948, the National Security Council issued Directive 10/2 calling for covert action against the USSR, and granting the authority to carry out covert
operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government. To this end, the Office of Policy Coordination
was created inside the new CIA. The OPC was quite unique; Frank Wisner, the head of the OPC, answered not to the CIA Director, but to the secretaries of
defense, state, and the NSC, and the OPC's actions were a secret even from the head of the CIA. Most CIA stations had two station chiefs, one working for the
OSO, and one working for the OPC.
</item 70>

<item 71>
Franklin Institute
The Franklin Institute is a science museum and the center of science education and research in Philadelphia, Pennsylvania. It is named after the American
scientist and statesman, Benjamin Franklin, and houses the Benjamin Franklin National Memorial. Founded in 1824, the Franklin Institute is one of the oldest
centers of science education and development in the United States.
</item 71>

<item 72>
Orenco Woods Nature Park
Orenco Woods Nature Park is a park located in Hillsboro, Oregon, United States. The site was formerly nine-hole Orenco Woods Golf Course in the Orenco
neighborhood owned by the Hillsboro Elks. The eastern edge is bounded by Cornelius Pass Road and the tracks for the MAX Blue Line form the northern boundary.
Rock Creek flows through the site between Orchard Park upstream and Noble Woods Park downstream, with the Rock Creek Trail planned to connect all three parks.
</item 72>

<item 73>
Ministry of Education, Science and Technology (Nepal)
The Ministry of Education, Science and Technology (Nepali: शिक्षा, विज्ञान तथा प्रविधि मन्त्रालय) is a governmental body of Nepal responsible for the overall
development of education in Nepal. The ministry is responsible for formulating educational policies and plans and managing and implementing them across the
country through the institutions under it. In 2018, under the second Oli cabinet, the portfolio of the ministry was enlarged and the portfolios of Science and
Technology were added to the then Ministry of Education, while the Ministry of Science and Technology was discontinued. The current minister of Education,
Science and Technology is Giriraj Mani Pokharel, who has already had this post in the first Oli cabinet in 2015.
</item 73>

<item 74>
Emergency Management Institute
EMI develops courses and implements training delivery systems to include residential onsite training; offsite delivery in partnership with Emergency Management
training systems, colleges, and universities; and technology-based mediums to conduct individual training courses for Emergency Management and Response
personnel across the United States.
</item 74>

<item 75>
Office of Science Education
The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education
program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in
both adults and children.
</item 75>

<item 76>
Eldercare Workforce Alliance
The Eldercare Workforce Alliance (EWA), a project of the Tides Center, is a coalition of 28 US national organizations that came together to focus on short- and
long-term healthcare workforce issues relating to older adults.
</item 76>

<item 77>
American Counseling Association
The nonprofit organization serves more than 55,000 members from various practice settings, including mental health counseling, marriage and family counseling,
addictions and substance use disorder counseling, school counseling, rehabilitation counseling, and career and employment counseling. Counseling professors and
students are also represented.
</item 77>

<item 78>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 78>

<item 79>
Fourth Church of Christ, Scientist (San Francisco, California)
The former Fourth Church of Christ, Scientist, now known as the Internet Archive, is a historic Christian Science church building located at 300 Funston Avenue,
corner of Clement Street, in the Richmond District of San Francisco, California. Built in 1923, it was designed by noted San Francisco architect Carl Werner in
the Classical Revival style of architecture.
</item 79>

<item 80>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 80>

<item 81>
United States Fish and Wildlife Service
The USFWS originated in 1871 as the United States Commission on Fish and Fisheries, more commonly referred to as the United States Fish Commission, created by
the United States Congress with the purpose of studying and recommending solutions to a noted decline in the stocks of food fish. Spencer Fullerton Baird was
appointed its first commissioner. In 1903, the Fish Commission was reorganized as the United States Bureau of Fisheries.
</item 81>

<item 82>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 82>

<item 83>
Archives of Scientific Psychology
Archives of Scientific Psychology is an open access academic journal published by the American Psychological Association. The journal publishes articles
pertaining to the many different sub-fields of psychology, including neuroscience and political psychology. The journal includes articles that cover the many
different research methodologies employed by psychologists. The editor-in-chief is Cecil R. Reynolds (Texas A&M University). It is abstracted and indexed in
PsycINFO.
</item 83>

<item 84>
Western Air Defense Sector
The WADS is one of two Sectors responsible to the North American Aerospace Defense Command (NORAD) and the Continental NORAD Region for peacetime air
sovereignty, strategic air defense, and airborne counter-drug operations in the continental United States. The other sector is the Eastern Air Defense Sector
(EADS). There was a third Sector, the Southeast Air Defense Sector, located at Tyndall Air Force Base in Florida; but it was closed in 2006.
</item 84>

<item 85>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 85>

<item 86>
Oklahoma City
Oklahoma City Community College in south Oklahoma City is the second-largest community college in the state. Rose State College is located east of Oklahoma City
in suburban Midwest City. Oklahoma State University–Oklahoma City is located in the "Furniture District" on the Westside. Northeast of the city is Langston
University, the state's historically black college (HBCU). Langston also has an urban campus in the eastside section of the city. Southern Nazarene University,
which was founded by the Church of the Nazarene, is a university located in suburban Bethany, which is surrounded by the Oklahoma City city limits.
</item 86>

<item 87>
Impression 5 Science Center
The Impression 5 Science Center, is a science museum located in downtown Lansing, Michigan. Formerly known as the "Impression 5 Museum", the center is located
in a historic wagon works factory on the Grand River. The name, "Impression 5", refers to the five senses.
</item 87>

<item 88>
Canadian Political Science Association
The Canadian Political Science Association (Association canadienne de science politique) is an organization of political scientists in Canada. It is a bilingual
organization and publishes the bilingual journal "Canadian Journal of Political Science (Revue canadienne de science politique)". The organization is
headquartered in Ottawa, Ontario and has an annual convention in conjunction with the Canadian Federation for the Humanities and Social Sciences.
</item 88>

<item 89>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 89>

<item 90>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 90>

<item 91>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 91>

<item 92>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 92>

<item 93>
Okinawa Institute of Science and Technology
The is an interdisciplinary graduate school located in Onna, Okinawa Prefecture, Japan. The school offers a 5-year PhD program in Science. Over half of the
faculty and students are recruited from outside Japan, and all education and research is conducted entirely in English.
</item 93>

<item 94>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 94>

<item 95>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 95>

<item 96>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 96>

<item 97>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 97>

<item 98>
United States Department of Health and Human Services
The Department of Health, Education, and Welfare was renamed the Department of Health and Human Services (HHS) in 1979, when its education functions were
transferred to the newly created United States Department of Education under the Department of Education Organization Act. HHS was left in charge of the Social
Security Administration, agencies constituting the Public Health Service, and Family Support Administration.
</item 98>

<item 99>
History of the Goddard Space Flight Center
Goddard Space Flight Center is NASA's first, and oldest, space center. It is named after Dr. Robert H. Goddard, the father of modern rocketry. Throughout its
history, the center has managed, developed, and operated many notable missions, including the Cosmic Background Explorer, the Hubble Space Telescope, the
Tracking and Data Relay Satellite System (TDRSS), the Lunar Reconnaissance Orbiter, and the Solar Dynamics Observatory.
</item 99>

<item 100>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 100>
=== END ITEM id=de391247db70760e ===

=== ITEM id=bf88d3c8932a08e5 ===
Gold sentences and facts:
Sentence 0: Gmina Jordanów is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the town of Jordanów, although the town is not part of the territory of the gmina.
  Fact 0.0: Gmina Jordanów is a rural gmina (administrative district).
  Fact 0.1: Gmina Jordanów is in Sucha County, Lesser Poland Voivodeship.
  Fact 0.2: Gmina Jordanów is in southern Poland.
  Fact 0.3: The seat of Gmina Jordanów is the town of Jordanów.
  Fact 0.4: The town of Jordanów is not part of the territory of Gmina Jordanów.
Sentence 1: The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is 5,738, that of Jordanów is 5,112, and the rural population is 61,469.
  Fact 1.0: The county covers an area.
  Fact 1.1: As of 2006, the total population of the county is 82,045.
  Fact 1.2: As of 2006, the population of Sucha Beskidzka is 9,726.
  Fact 1.3: As of 2006, the population of Maków Podhalański is 5,738.
  Fact 1.4: As of 2006, the population of Jordanów is 5,112.
  Fact 1.5: As of 2006, the rural population of the county is 61,469.

Retrieved items:
<item 1>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 1>

<item 2>
Gmina Bystra-Sidzina
Gmina Bystra-Sidzina is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the village of
Bystra; it also contains the village of Sidzina.
</item 2>

<item 3>
Gmina Jordanów
Gmina Jordanów is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the town of Jordanów,
although the town is not part of the territory of the gmina.
</item 3>

<item 4>
Suraż
Suraż, which has a long and rich history, and was a royal town in the Kingdom of Poland, currently is one of the smallest municipalities of the country, with a
population of only 1012 (as of June 30, 2012).
</item 4>

<item 5>
Sucha County
The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is
5,738, that of Jordanów is 5,112, and the rural population is 61,469.
</item 5>

<item 6>
Gmina Sokołów Podlaski
Gmina Sokołów Podlaski is a rural gmina (administrative district) in Sokołów County, Masovian Voivodeship, in east-central Poland. Its seat is the town of
Sokołów Podlaski, although the town is not part of the territory of the gmina.
</item 6>

<item 7>
Nowy Jawor
Nowy Jawor is a village in the administrative district of Gmina Pawłów, within Starachowice County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately south of Pawłów, south of Starachowice, and east of the regional capital Kielce.
</item 7>

<item 8>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 8>

<item 9>
Beszyce
Beszyce is a village in the administrative district of Gmina Koprzywnica, within Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Koprzywnica, south-west of Sandomierz, and south-east of the regional capital Kielce.
</item 9>

<item 10>
Brzyska Wola
Brzyska Wola (, "Brys’ka Volia") is a village in the administrative district of Gmina Kuryłówka, within Leżajsk County, Subcarpathian Voivodeship, in
south-eastern Poland. It lies approximately north-east of Kuryłówka, north-east of Leżajsk, and north-east of the regional capital Rzeszów.
</item 10>
=== END ITEM id=bf88d3c8932a08e5 ===
