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

=== ITEM id=524305df17f3ea78 ===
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
United States Environmental Protection Agency
The United States Environmental Protection Agency (EPA or sometimes U.S. EPA) is an agency of the federal government of the United States which was created for
the purpose of protecting human health and the environment by writing and enforcing regulations based on laws passed by Congress. President Richard Nixon
proposed the establishment of EPA and it began operation on December 2, 1970, after Nixon signed an executive order. The order establishing the EPA was ratified
by committee hearings in the House and Senate. The agency is led by its Administrator, who is appointed by the President and approved by Congress. The current
Administrator is Scott Pruitt. The EPA is not a Cabinet department, but the Administrator is normally given cabinet rank.
</item 1>

<item 2>
Office of Innovation and Improvement
The Office of Innovation and Improvement (OII) is responsible for managing innovation grants and policy for the United States Department of Education.
</item 2>

<item 3>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 3>

<item 4>
United States Department of Homeland Security
Customs and Border Protection Federal Emergency Management Agency U.S. Immigration and Customs Enforcement Transportation Security Administration United States
Coast Guard National Protection and Programs Directorate United States Secret Service Federal Law Enforcement Training Center Citizenship & Immigration Services
Ombudsmen Domestic Nuclear Detection Office Management Directorate Office for Civil Rights & Civil Liberties Office of General Counsel Office of Health Affairs
Office of Intelligence & Analysis Office of Legislative Affairs Office of Operations Coordination Office of Partnership & Engagement Office of Policy Office of
Public Affairs Office of the Inspector General Privacy Office Science & Technology Directorate Website www.dhs.gov ``The DHS March ''
</item 4>

<item 5>
Programme for International Student Assessment
The Programme for International Student Assessment (PISA) is a worldwide study by the Organisation for Economic Co-operation and Development (OECD) in member
and non-member nations of 15 - year - old school pupils' scholastic performance on mathematics, science, and reading. It was first performed in 2000 and then
repeated every three years. Its aim is to provide comparable data with a view to enabling countries to improve their education policies and outcomes. It
measures problem solving and cognition in daily life.
</item 5>

<item 6>
Emergency Management Institute
The Emergency Management Institute (EMI) of the United States Federal Emergency Management Agency serves as the national focal point for the development and
delivery of emergency management training to enhance the capabilities of state, territorial, local, and tribal government officials; volunteer organizations;
FEMA's disaster workforce; other Federal agencies; and the public and private sectors to minimize the impact of disasters and emergencies on the American
public. EMI curricula are structured to meet the needs of this diverse audience with an emphasis on separate organizations working together in all-hazards
emergencies to save lives and protect property. Particular emphasis is placed on governing doctrine such as the National Response Framework (NRF), National
Incident Management System (NIMS), and the National Preparedness Guidelines. EMI is fully accredited by the International Association for Continuing Education
and Training (IACET) and the American Council on Education (ACE). The instruction is based upon the principles of Emergency Management and instructional systems
design, which create a framework within whole communities to reduce vulnerability to hazards and to cope with disasters.
</item 6>

<item 7>
Impression 5 Science Center
The Impression 5 Science Center, is a science museum located in downtown Lansing, Michigan. Formerly known as the "Impression 5 Museum", the center is located
in a historic wagon works factory on the Grand River. The name, "Impression 5", refers to the five senses.
</item 7>

<item 8>
Internet Society
The Internet Society (ISOC) is an American nonprofit organization founded in 1992 to provide leadership in Internet-related standards, education, access, and
policy. Its mission is "to promote the open development, evolution and use of the Internet for the benefit of all people throughout the world".
</item 8>

<item 9>
United States Fish and Wildlife Service
The USFWS originated in 1871 as the United States Commission on Fish and Fisheries, more commonly referred to as the United States Fish Commission, created by
the United States Congress with the purpose of studying and recommending solutions to a noted decline in the stocks of food fish. Spencer Fullerton Baird was
appointed its first commissioner. In 1903, the Fish Commission was reorganized as the United States Bureau of Fisheries.
</item 9>

<item 10>
The Astronomical Journal
The Astronomical Journal (often abbreviated "AJ" in scientific papers and references) is a peer-reviewed monthly scientific journal owned by the American
Astronomical Society and currently published by IOP Publishing. It is one of the premier journals for astronomy in the world. Until 2008, the journal was
published by the University of Chicago Press on behalf of the American Astronomical Society. The reasons for the change were given by the society as the desire
of the University of Chicago Press to revise its financial arrangement and their plans to change from the particular software that had been developed in-house.
The other two publications of the society, the "Astrophysical Journal" and its supplement series, followed in January 2009.
</item 10>

<item 11>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 11>

<item 12>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 12>

<item 13>
Central Intelligence Agency
On 18 June 1948, the National Security Council issued Directive 10/2 calling for covert action against the USSR, and granting the authority to carry out covert
operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government. To this end, the Office of Policy Coordination
was created inside the new CIA. The OPC was quite unique; Frank Wisner, the head of the OPC, answered not to the CIA Director, but to the secretaries of
defense, state, and the NSC, and the OPC's actions were a secret even from the head of the CIA. Most CIA stations had two station chiefs, one working for the
OSO, and one working for the OPC.
</item 13>

<item 14>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 14>

<item 15>
Archives of Scientific Psychology
Archives of Scientific Psychology is an open access academic journal published by the American Psychological Association. The journal publishes articles
pertaining to the many different sub-fields of psychology, including neuroscience and political psychology. The journal includes articles that cover the many
different research methodologies employed by psychologists. The editor-in-chief is Cecil R. Reynolds (Texas A&M University). It is abstracted and indexed in
PsycINFO.
</item 15>

<item 16>
International Commission on Stratigraphy
It is a subordinate body of the International Union of Geological Sciences—of which it is the largest body within the organisation—and of which it is
essentially a permanent working subcommittee that meets far more regularly than the quadrennial meetings scheduled by the IUGS, when it meets as a congress or
membership of the whole.
</item 16>

<item 17>
Okinawa Institute of Science and Technology
The is an interdisciplinary graduate school located in Onna, Okinawa Prefecture, Japan. The school offers a 5-year PhD program in Science. Over half of the
faculty and students are recruited from outside Japan, and all education and research is conducted entirely in English.
</item 17>

<item 18>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 18>

<item 19>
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
</item 19>

<item 20>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 20>

<item 21>
United States Department of Health and Human Services
The Department of Health, Education, and Welfare was renamed the Department of Health and Human Services (HHS) in 1979, when its education functions were
transferred to the newly created United States Department of Education under the Department of Education Organization Act. HHS was left in charge of the Social
Security Administration, agencies constituting the Public Health Service, and Family Support Administration.
</item 21>

<item 22>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 22>

<item 23>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 23>

<item 24>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 24>

<item 25>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 25>

<item 26>
Office of Science Education
The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education
program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in
both adults and children.
</item 26>

<item 27>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 27>

<item 28>
Eldercare Workforce Alliance
The Eldercare Workforce Alliance (EWA), a project of the Tides Center, is a coalition of 28 US national organizations that came together to focus on short- and
long-term healthcare workforce issues relating to older adults.
</item 28>

<item 29>
JAXA
On 1 October 2003, three organizations were merged to form the new JAXA: Japan's Institute of Space and Astronautical Science (ISAS), the National Aerospace
Laboratory of Japan (NAL), and National Space Development Agency of Japan (NASDA). JAXA was formed as an Independent Administrative Institution administered by
the Ministry of Education, Culture, Sports, Science and Technology (MEXT) and the Ministry of Internal Affairs and Communications (MIC).Before the merger, ISAS
was responsible for space and planetary research, while NAL was focused on aviation research. NASDA, which was founded on 1 October 1969, had developed rockets,
satellites, and also built the Japanese Experiment Module. The old NASDA headquarters were located at the current site of the Tanegashima Space Center, on
Tanegashima Island, 115 kilometers south of Kyūshū. NASDA also trained Japanese astronauts, who flew with the US Space Shuttles.The Basic Space Law was passed
in 2008, and the jurisdictional authority of JAXA moved from MEXT to the Strategic Headquarters for Space Development (SHSD) in the Cabinet, led by the Prime
Minister.
</item 29>

<item 30>
Canadian Political Science Association
The Canadian Political Science Association (Association canadienne de science politique) is an organization of political scientists in Canada. It is a bilingual
organization and publishes the bilingual journal "Canadian Journal of Political Science (Revue canadienne de science politique)". The organization is
headquartered in Ottawa, Ontario and has an annual convention in conjunction with the Canadian Federation for the Humanities and Social Sciences.
</item 30>

<item 31>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 31>

<item 32>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 32>

<item 33>
Kansas Academy of Mathematics and Science
The Kansas Academy of Mathematics and Science (KAMS) is a two-year, residential, early-entrance-to-college program for U.S. high school juniors and seniors who
are academically talented in the areas of mathematics and science. Located on the Fort Hays State University campus in Hays, Kansas, students concurrently
complete their last two years of high school while earning over 60 college credits.
</item 33>

<item 34>
United States Copyright Office
The United States Copyright Office (sometimes abbreviated USCO), a part of the Library of Congress, is the official U.S. government body that maintains records
of copyright registration in the United States including a Copyright Catalog. It is used by copyright title searchers who are attempting to clear a chain of
title for copyrighted works.
</item 34>

<item 35>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 35>

<item 36>
Age of Enlightenment
Scientific academies and societies grew out of the Scientific Revolution as the creators of scientific knowledge in contrast to the scholasticism of the
university. During the Enlightenment, some societies created or retained links to universities. However, contemporary sources distinguished universities from
scientific societies by claiming that the university's utility was in the transmission of knowledge, while societies functioned to create knowledge. As the role
of universities in institutionalized science began to diminish, learned societies became the cornerstone of organized science. Official scientific societies
were chartered by the state in order to provide technical expertise. Most societies were granted permission to oversee their own publications, control the
election of new members, and the administration of the society. After 1700, a tremendous number of official academies and societies were founded in Europe, and
by 1789 there were over seventy official scientific societies. In reference to this growth, Bernard de Fontenelle coined the term "the Age of Academies" to
describe the 18th century.
</item 36>

<item 37>
History of the Goddard Space Flight Center
Goddard Space Flight Center is NASA's first, and oldest, space center. It is named after Dr. Robert H. Goddard, the father of modern rocketry. Throughout its
history, the center has managed, developed, and operated many notable missions, including the Cosmic Background Explorer, the Hubble Space Telescope, the
Tracking and Data Relay Satellite System (TDRSS), the Lunar Reconnaissance Orbiter, and the Solar Dynamics Observatory.
</item 37>

<item 38>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 38>

<item 39>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 39>

<item 40>
Franklin Institute
The Franklin Institute is a science museum and the center of science education and research in Philadelphia, Pennsylvania. It is named after the American
scientist and statesman, Benjamin Franklin, and houses the Benjamin Franklin National Memorial. Founded in 1824, the Franklin Institute is one of the oldest
centers of science education and development in the United States.
</item 40>

<item 41>
United States Snooker Association
The United States Snooker Association (USSA) is the internationally recognized governing body of the sport of snooker in the United States, with its current
headquarters registered in Berkeley, California.
</item 41>

<item 42>
New York City
The FDNY headquarters is located at 9 MetroTech Center in Downtown Brooklyn, and the FDNY Fire Academy is located on Randalls Island. There are three Bureau of
Fire Communications alarm offices which receive and dispatch alarms to appropriate units. One office, at 11 Metrotech Center in Brooklyn, houses
Manhattan/Citywide, Brooklyn, and Staten Island Fire Communications. The Bronx and Queens offices are in separate buildings.
</item 42>

<item 43>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 43>

<item 44>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 44>

<item 45>
Imperial College London
The Royal School of Mines was established by Sir Henry de la Beche in 1851, developing from the Museum of Economic Geology, a collection of minerals, maps and
mining equipment. He created a school which laid the foundations for the teaching of science in the country, and which has its legacy today at Imperial. Prince
Albert was a patron and supporter of the later developments in science teaching, which led to the Royal College of Chemistry becoming part of the Royal School
of Mines, to the creation of the Royal College of Science and eventually to these institutions becoming part of his plan for South Kensington being an
educational region.
</item 45>

<item 46>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 46>

<item 47>
Fourth Church of Christ, Scientist (San Francisco, California)
The former Fourth Church of Christ, Scientist, now known as the Internet Archive, is a historic Christian Science church building located at 300 Funston Avenue,
corner of Clement Street, in the Richmond District of San Francisco, California. Built in 1923, it was designed by noted San Francisco architect Carl Werner in
the Classical Revival style of architecture.
</item 47>

<item 48>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 48>

<item 49>
American Counseling Association
The nonprofit organization serves more than 55,000 members from various practice settings, including mental health counseling, marriage and family counseling,
addictions and substance use disorder counseling, school counseling, rehabilitation counseling, and career and employment counseling. Counseling professors and
students are also represented.
</item 49>

<item 50>
Ministry of Education, Science and Technology (Nepal)
The Ministry of Education, Science and Technology (Nepali: शिक्षा, विज्ञान तथा प्रविधि मन्त्रालय) is a governmental body of Nepal responsible for the overall
development of education in Nepal. The ministry is responsible for formulating educational policies and plans and managing and implementing them across the
country through the institutions under it. In 2018, under the second Oli cabinet, the portfolio of the ministry was enlarged and the portfolios of Science and
Technology were added to the then Ministry of Education, while the Ministry of Science and Technology was discontinued. The current minister of Education,
Science and Technology is Giriraj Mani Pokharel, who has already had this post in the first Oli cabinet in 2015.
</item 50>
=== END ITEM id=524305df17f3ea78 ===

=== ITEM id=06bb96f2d1e2238c ===
Gold sentences and facts:
Sentence 0: Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been built over the creek. Its main tributary is East Branch Raven Creek.
  Fact 0.0: Raven Creek is a tributary of Fishing Creek.
  Fact 0.1: Raven Creek is in Columbia County, Pennsylvania, United States.
  Fact 0.2: Raven Creek flows through Sugarloaf Township, Benton Township, and Fishing Creek Township.
  Fact 0.3: The watershed of Raven Creek has an area.
  Fact 0.4: Numerous bridges, both covered and non-covered, have been built over Raven Creek.
  Fact 0.5: The main tributary of Raven Creek is East Branch Raven Creek.
Sentence 1: Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984 joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial rulings.
  Fact 1.0: Other states with long histories of no death penalty include Wisconsin, Rhode Island, Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont.
  Fact 1.1: Wisconsin is the only state with only one execution.
  Fact 1.2: Rhode Island had the death penalty reintroduced later, but it was unused and abolished again.
  Fact 1.3: The District of Columbia has abolished the death penalty.
  Fact 1.4: The District of Columbia last used the death penalty in 1957.
  Fact 1.5: Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum.
  Fact 1.6: Oregon reinstated the death penalty in a 1984 joint death penalty/life imprisonment referendum.
  Fact 1.7: The 1984 Oregon reinstatement referendum passed by an even higher margin than the 1964 abolition vote.
  Fact 1.8: A similar 1978 Oregon referendum succeeded but was not implemented due to judicial rulings.
Sentence 2: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 2.0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare.
  Fact 2.1: In its first year (1914), the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 2.2: Some members of the Prohibition Party were members of the Suffrage movement.
  Fact 2.3: The Socialist Party was similar to the Progressive Party in the county.
  Fact 2.4: The Socialist Party tried to make change from the outskirts of government.
  Fact 2.5: Socialism failed in its first year.
  Fact 2.6: Socialism still received attention from the press in its first year.
  Fact 2.7: The press was aware of the October Revolution (1918) in Russia, led by a similarly named government led by Vladimir Lenin.
  Fact 2.8: Russia is now the Soviet Union.

Retrieved items:
<item 1>
Capital punishment in the United States
Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions
that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping
in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital
felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and
perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
</item 1>

<item 2>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states and the federal government. Its existence can be traced to the beginning
of the American colonies. The United States is the only Western country currently applying the death penalty, one of 57 countries worldwide applying it, and was
the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 2>

<item 3>
Capital punishment in the United States
Congress acted defiantly toward the Supreme Court by passing the Drug Kingpin Act of 1988 and the Federal Death Penalty Act of 1994 that made roughly fifty
crimes punishable by death, including crimes that do not always involve the death of someone. Such non-death capital offenses include treason, espionage (spying
for another country), and high-level drug trafficking. Since no one has yet been sentenced to death for such non-death capital offenses, the Supreme Court has
not ruled on their constitutionality.
</item 3>

<item 4>
Capital punishment in the United States
Only around 6 percent of death sentences are overturned on state collateral review. In 2010, the death sentences of 53 inmates were overturned as a result of
legal appeals or high court reversals.
</item 4>

<item 5>
Furman v. Georgia
In the following four years, 37 states enacted new death penalty laws aimed at overcoming the court's concerns about arbitrary imposition of the death penalty.
Several statutes that mandated bifurcated trials, with separate guilt - innocence and sentencing phases, and imposing standards to guide the discretion of
juries and judges in imposing capital sentences, were upheld in a series of Supreme Court decisions in 1976, led by Gregg v. Georgia. Other statutes enacted in
response to Furman, such as Louisiana's which mandated imposition of the death penalty upon conviction of a certain crime, were struck down in cases of that
same year.
</item 5>

<item 6>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states, the federal government, and the military. Its existence can be traced
to the beginning of the American colonies. The United States is the only Western country currently applying the death penalty, one of 54 countries worldwide
applying it, and was the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 6>

<item 7>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 7>

<item 8>
Capital punishment in the United States
Within the context of the overall murder rate, the death penalty cannot be said to be widely or routinely used in the United States; in recent years the average
has been about one execution for about every 700 murders committed, or 1 execution for about every 325 murder convictions. However, 32 of the 50 states still
execute people. Among them, Alabama has the highest per capita rate of death sentences. This is due to judges overriding life imprisonment sentences and
imposing the death penalty. No other states allow this.
</item 8>

<item 9>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 9>

<item 10>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 10>

<item 11>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 11>

<item 12>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 12>

<item 13>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 13>

<item 14>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 14>

<item 15>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 15>

<item 16>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 16>

<item 17>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 17>

<item 18>
Capital punishment in Oregon
In 1984, Measure 6 amended the state constitution to once more make the death penalty legal. Measure 7, a statutory measure passed in the same year, required a
separate sentencing hearing before a jury in cases of aggravated murder.
</item 18>

<item 19>
Capital punishment in the United States
At times when a death sentence is affirmed on direct review, it is considered final. Yet, supplemental methods to attack the judgment, though less familiar than
a typical appeal, do remain. These supplemental remedies are considered collateral review, that is, an avenue for upsetting judgments that have become otherwise
final. Where the prisoner received his death sentence in a state-level trial, as is usually the case, the first step in collateral review is state collateral
review. (If the case is a federal death penalty case, it proceeds immediately from direct review to federal habeas corpus.) Although all states have some type
of collateral review, the process varies widely from state to state. Generally, the purpose of these collateral proceedings is to permit the prisoner to
challenge his sentence on grounds that could not have been raised reasonably at trial or on direct review. Most often these are claims, such as ineffective
assistance of counsel, which requires the court to consider new evidence outside the original trial record, something courts may not do in an ordinary appeal.
State collateral review, though an important step in that it helps define the scope of subsequent review through federal habeas corpus, is rarely successful in
and of itself.
</item 19>

<item 20>
Capital punishment in Ireland
Capital punishment in the Republic of Ireland was abolished in statute law in 1990, having been abolished in 1964 for most offences including ordinary murder.
The last to be executed was Michael Manning, hanged for murder in 1954. All subsequent death sentences, the last handed down in 1985, were commuted by the
President, on the advice of the Government, to terms of imprisonment of up to 40 years. The Twenty - first Amendment of the constitution, passed by referendum
in 2001, prohibits the reintroduction of the death penalty, even during a state of emergency or war. Capital punishment is also forbidden by several human
rights treaties to which the state is a party.
</item 20>
=== END ITEM id=06bb96f2d1e2238c ===

=== ITEM id=12df3c6badc512ae ===
Gold sentences and facts:
Sentence 0: Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
  Fact 0.0: Another common measurement of personal income is the mean household income.
  Fact 0.1: The mean household income is different from the median household income.
  Fact 0.2: The median household income divides all households in two halves.
  Fact 0.3: The mean income is the average income earned by American households.
  Fact 0.4: The mean income is calculated by dividing the income of all households by the number of all households.
  Fact 0.5: The mean income is usually more affected by the relatively unequal distribution of income, which tilts towards the top.
  Fact 0.6: As a result, the mean tends to be higher than the median income.
  Fact 0.7: Top earning households boost the mean income.
  Fact 0.8: Overall, the mean household income in the United States was $72,641 according to the US Census Bureau 2014 Annual Social and Economic Supplement.
Sentence 1: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 1.0: Aaron Spelling was born April 22, 1923.
  Fact 1.1: Aaron Spelling died June 23, 2006.
  Fact 1.2: Aaron Spelling was an American film and television producer.
  Fact 1.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 1.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 1.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 1.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 1.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 1.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 1.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 1.10: Aaron Spelling also served as producer of Mod Squad (1968–1973).
  Fact 1.11: Aaron Spelling also served as producer of The Rookies (1972–1976).
  Fact 1.12: Aaron Spelling also served as producer of Sunset Beach (1997–1999).
Sentence 2: This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985 and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking 40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
  Fact 2.0: The show was one of the few failures from Aaron Spelling's production company in its history.
  Fact 2.1: ABC picked the show to debut right after the Super Bowl in 1985.
  Fact 2.2: The show was heavily promoted during the Super Bowl game.
  Fact 2.3: The promotion resulted in high ratings for the show at first.
  Fact 2.4: The show was cancelled three months into its run.
  Fact 2.5: The show ranked 40th out of 104 programs that aired that season.
  Fact 2.6: The show had an average 15.76 household rating, according to TVTango.com.
  Fact 2.7: The ratings decline was blamed on ABC's repeated changing of the show's timeslot.
  Fact 2.8: ABC settled on Monday nights at 10:00 p.m. for the show.
  Fact 2.9: That Monday 10:00 p.m. slot was known as "the graveyard slot."

Retrieved items:
<item 1>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 1>

<item 2>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 2>

<item 3>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 3>

<item 4>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 4>

<item 5>
Aaron Spelling
Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels
(1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed
(1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
</item 5>

<item 6>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 6>

<item 7>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 7>

<item 8>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 8>

<item 9>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 9>

<item 10>
State income tax
Nine U.S. states do not level a broad - based individual income tax. Some of these do tax certain forms of personal income:
</item 10>
=== END ITEM id=12df3c6badc512ae ===

=== ITEM id=f9fbbf108e7a8daf ===
Gold sentences and facts:
Sentence 0: The Texian Army, also known as the Army of Texas and the Army of the People, was a military organization consisting of volunteer and regular soldiers who fought against the Mexican army during the Texas Revolution. Approximately 3,700 men joined the army between October 2, 1835, during the Battle of Gonzales through the end of the war on April 21, 1836, at the Battle of San Jacinto. After gaining independence the Texian Army would be officially known as the Army of the Republic of Texas. In 1846, after the annexation of Texas by the United States, the Army of the Republic of Texas merged with the US Army. Sam Houston became the new commander in chief of the new Texas army.
  Fact 0.0: The Texian Army, also known as the Army of Texas and the Army of the People, was a military organization.
  Fact 0.1: The Texian Army consisted of volunteer and regular soldiers.
  Fact 0.2: The Texian Army fought against the Mexican army during the Texas Revolution.
  Fact 0.3: Approximately 3,700 men joined the Texian Army between October 2, 1835, during the Battle of Gonzales.
  Fact 0.4: The Texian Army's enlistment period ran through the end of the war on April 21, 1836, at the Battle of San Jacinto.
  Fact 0.5: After gaining independence, the Texian Army was officially known as the Army of the Republic of Texas.
  Fact 0.6: In 1846, after the annexation of Texas by the United States, the Army of the Republic of Texas merged with the US Army.
  Fact 0.7: Sam Houston became the new commander in chief of the new Texas army.
Sentence 1: The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina, Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district offices located in New Waverly.
  Fact 1.0: The Sam Houston National Forest is one of four National Forests in Texas.
  Fact 1.1: The Sam Houston National Forest is located 50 miles north of Houston.
  Fact 1.2: The Sam Houston National Forest is administered together with the other three United States National Forests and two National Grasslands located entirely in Texas.
  Fact 1.3: The forest is administered from common offices in Lufkin, Texas.
  Fact 1.4: The administered units include Angelina, Davy Crockett, Sabine, and Sam Houston National Forests.
  Fact 1.5: The administered units include Caddo National Grassland and Lyndon B. Johnson National Grassland.
  Fact 1.6: There are local ranger district offices of the Sam Houston National Forest located in New Waverly.

Retrieved items:
<item 1>
Edward Burleson
Edward Burleson (December 15, 1798 – December 26, 1851) was the third Vice President of the Republic of Texas. After Texas was annexed to the United States, he
served in the State Senate. Prior to his government service in Texas, he was a commander of Texian Army forces during the Texas Revolution. Before moving to
Texas, he served in militias in Alabama, Missouri, and Tennessee, and fought in the War of 1812. Burleson was the soldier that was given Santa Anna's sword when
he surrendered.
</item 1>

<item 2>
Oscar Branch Colquitt
Oscar Branch Colquitt (December 16, 1861 – March 8, 1940) was the 25th Governor of Texas from January 17, 1911 to January 19, 1915. He was a member of the
Democratic Party. Gov. Colquitt defended the actions of the Texas Rangers who allegedly crossed into Mexico in pursuit of the body of Clemente Vergara in March
1914.
</item 2>

<item 3>
Governor of Texas
The state's first constitution in 1845 established the office of governor, to serve for two years, but no more than four years out of every six (essentially a
limit of no more than two consecutive terms). The 1861 secessionist constitution set the term start date at the first Monday in the November following the
election. The 1866 constitution, adopted just after the American Civil War, increased terms to 4 years, but no more than 8 years out of every 12, and moved the
start date to the first Thursday after the organization of the legislature, or ``as soon thereafter as practicable ''. The Reconstruction constitution of 1869
removed the limit on terms, Texas remains one of 14 states with no gubernatorial term limit. The present constitution of 1876 shortened terms back to two years,
but a 1972 amendment increased it again to four years.
</item 3>

<item 4>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 4>

<item 5>
Lieutenant Governor of Texas
Lieutenant Governor and President of the Senate of Texas Seal of the Lieutenant Governor Incumbent Dan Patrick since January 20, 2015 Style The Honorable Term
length Four years, no term limits Inaugural holder Albert Clinton Horton 1846 Formation Texas Constitution Website Office of the Lieutenant Governor
</item 5>

<item 6>
Texas Revolution
The Texas Revolution (October 2, 1835 -- April 21, 1836) was a rebellion of colonists from the United States and Tejanos (Texas Mexicans) in putting up armed
resistance to the centralist government of Mexico. While the uprising was part of a larger one that included other provinces opposed to the regime of President
Antonio López de Santa Anna, the Mexican government believed the United States had instigated the Texas insurrection with the goal of annexation. The Mexican
Congress passed the Tornel Decree, declaring that any foreigners fighting against Mexican troops ``will be deemed pirates and dealt with as such, being citizens
of no nation presently at war with the Republic and fighting under no recognized flag. ''Only the province of Texas succeeded in breaking with Mexico,
establishing the Republic of Texas, and eventually being annexed by the United States.
</item 6>

<item 7>
Sam Houston National Forest
The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other
three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina,
Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district
offices located in New Waverly.
</item 7>

<item 8>
Texian Army
The Texian Army, also known as the Army of Texas and the Army of the People, was a military organization consisting of volunteer and regular soldiers who fought
against the Mexican army during the Texas Revolution. Approximately 3,700 men joined the army between October 2, 1835, during the Battle of Gonzales through the
end of the war on April 21, 1836, at the Battle of San Jacinto. After gaining independence the Texian Army would be officially known as the Army of the Republic
of Texas. In 1846, after the annexation of Texas by the United States, the Army of the Republic of Texas merged with the US Army. Sam Houston became the new
commander in chief of the new Texas army.
</item 8>

<item 9>
Texas Declaration of Independence
Texas Declaration of Independence 1836 facsimile of the Texas Declaration of Independence Created March 2, 1836 Ratified March 3, 1836 Location Engrossed copy:
Texas State Library and Archives Commission Signatories 60 delegates to the Consultation Purpose To announce and explain separation from Mexico
</item 9>

<item 10>
William B. Travis
William Barret "Buck" Travis (August 1, 1809 – March 6, 1836) was a 19th-century American lawyer and soldier. At the age of 26, he was a lieutenant colonel in
the Texas Army. He died at the Battle of the Alamo during the Texas Revolution. Travis County and Travis Park were named after him for being the commander of
the Republic of Texas at the Battle of the Alamo.
</item 10>
=== END ITEM id=f9fbbf108e7a8daf ===

=== ITEM id=409ec8d74bafb688 ===
Gold sentences and facts:
Sentence 0: ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines was established in the University of the Philippines on 3 July 1922.
  Fact 0.0: ROTC in the Philippines began in 1912.
  Fact 0.1: ROTC in the Philippines began when the Philippine Constabulary commenced military instruction at the University of the Philippines.
  Fact 0.2: The University of the Philippines' Board of Regents made representations to the United States Department of War through the Governor-General.
  Fact 0.3: The Board of Regents received the services of a United States Army officer through the Governor-General.
  Fact 0.4: The United States Army officer took on the duties of a professor of Military Science.
  Fact 0.5: Through this arrangement, the first official ROTC unit in the Philippines was established in the University of the Philippines.
  Fact 0.6: The first official ROTC unit in the Philippines was established on 3 July 1922.
Sentence 1: He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
  Fact 1.0: This person was born on August 18, 1926.
  Fact 1.1: This person was born to Ernesto Alcala and Elpidia Zarate.
  Fact 1.2: This person was born in Daraga, Albay.
  Fact 1.3: This person received a scholarship from the Manila Times, granted by publisher Ramón Roces.
  Fact 1.4: This person obtained a Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950.
  Fact 1.5: This person became a professor at the University of the Philippines from 1951 to 1981.
  Fact 1.6: This person received the Australian Cultural Award accompanied by a travel study grant in 1975.

Retrieved items:
<item 1>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 1>

<item 2>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 2>

<item 3>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 3>

<item 4>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 4>

<item 5>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 5>

<item 6>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 6>

<item 7>
Reserve Officers' Training Corps (Philippines)
ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The
university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a
United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines
was established in the University of the Philippines on 3 July 1922.
</item 7>

<item 8>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 8>

<item 9>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 9>

<item 10>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 10>
=== END ITEM id=409ec8d74bafb688 ===
