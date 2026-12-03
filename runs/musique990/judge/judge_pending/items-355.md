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

This file has 1 items.

=== ITEM id=56014839a43641a8 ===
Gold sentences and facts:
Sentence 0: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 0.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 0.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 0.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 0.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 0.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.
Sentence 1: Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna" in 2013.
  Fact 1.0: Esegine Allen was born on 28 March 1986.
  Fact 1.1: Esegine Allen, better known by his stage name Orezi, is a Nigerian musician from Delta State.
  Fact 1.2: Orezi rose to prominence with his song 'Rihanna' in 2013.

Retrieved items:
<item 1>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 1>

<item 2>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 2>

<item 3>
Nigeria
According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim, 40% are Christians and 10% adhere to local religions.
But in some recent report, the Christian population is now sightly larger than the Muslim population. An 18 December 2012 report on religion and public life by
the Pew Research Center stated that in 2010, 49.3 percent of Nigeria's population was Christian, 48.8 percent was Muslim, and 1.9 percent were followers of
indigenous and other religions, or unaffiliated. Additionally, the 2010s census of Association of Religion Data Archives has reported that 46.5 percent of the
total population is Christian, slightly bigger than the Muslim population of 45.5 percent, and that 7.7 percent are members of other religious groups.
</item 3>

<item 4>
Eswatini
Nominations take place at the chiefdoms. On the day of nomination, the name of the nominee is raised by a show of hand and the nominee is given an opportunity
to indicate whether he or she accepts the nomination. If he or she accepts it, he or she must be supported by at least ten members of that chiefdom. The
nominations are for the position of Member of Parliament, Constituency Headman (Indvuna) and the Constituency Executive Committee (Bucopho). The minimum number
of nominees is four and the maximum is ten.
</item 4>

<item 5>
2015 Nigerian general election
General elections were held in Nigeria on 28 and 29 March 2015, the fifth quadrennial election to be held since the end of military rule in 1999. Voters elected
the President and members to the House of Representatives and the Senate. The incumbent president, Goodluck Jonathan sought his second and final term.
</item 5>

<item 6>
Ignazio Corrao
Ignazio Corrao (born 14 January 1984) is an Italian politician for the Five Star Movement and he is a member of the European Parliament since 2014.
</item 6>

<item 7>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 7>

<item 8>
Sulaiman Mohammed Nazif
Sulaiman Mohammed Nazif (born 14 April 1970) was elected Senator for the Bauchi North constituency of Bauchi State, Nigeria, taking office on 29 May 2007. He
was elected on the Action Congress (AC) platform.
</item 8>

<item 9>
Jasti Chelameswar
Jasti Chelameswar (born 23 June 1953) was a judge of the Supreme Court of India. He retired on 22 June 2018 as the second most senior Supreme court judge.
Earlier, he was the Chief Justice of the High Court of Kerala and Gauhati High Court. He was also one of the 4 judges who held a controversial press conference
against the Chief Justice of India, Dipak Misra.
</item 9>

<item 10>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 10>

<item 11>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 11>

<item 12>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 12>

<item 13>
Yabakei
The gorge of is a nationally designated Place of Scenic Beauty spanning the municipalities of Kusu and Nakatsu in Ōita Prefecture, Japan. Located within
Yaba-Hita-Hikosan Quasi-National Park, it was selected as one of the 100 Landscapes of Japan during the Shōwa era.
</item 13>

<item 14>
Joseph Abiodun Adetiloye
Joseph Abiodun Adetiloye (Odo-Owa, Ekiti State, 25 December 1929 - Odo-Owa, Ekiti State, 14 December 2012) was the former Primate of the Church of Nigeria. He
was married briefly for 11 months, until his wife's death in 1968; they had a son.
</item 14>

<item 15>
Sokoto State
Sokoto, usually referred to as Sokoto State to distinguish it from the city of Sokoto, is located in the extreme northwest of Nigeria, near to the confluence of
the Sokoto River and the Rima River. As of 2005 it has an estimated population of more than 4.2 million. Sokoto City is the modern-day capital of Sokoto State
(and its predecessor, the Northwestern State).
</item 15>

<item 16>
Supreme Court of India
Supreme court judges retire at the age of 65. However, there have been suggestions from the judges of the Supreme Court of India to provide for a fixed term for
the judges including the Chief Justice of India.
</item 16>

<item 17>
Dan Reitz
Dan Reitz (born 1954) is a former Democratic member of the Illinois House of Representatives, representing the 116th District from his July 23, 1997 appointment
until he stepped down in May 2011. Jerry Costello II was appointed to serve the remainder of Reitz's term.
</item 17>

<item 18>
Roberto Irineu Marinho
Roberto Irineu Marinho was born in Rio de Janeiro, RJ, the eldest son of three of the late Roberto Marinho.
</item 18>

<item 19>
Mostyn Hanger
Sir (John) Mostyn Hanger (3 January 190811 August 1980) was a judge in the Australian state of Queensland, rising to become Chief Justice and Administrator of
the state.
</item 19>

<item 20>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 20>

<item 21>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 21>

<item 22>
Festus Olabode Ola
Festus Olabode Ola (born 12 November 1956) was elected Senator for Ekiti Central constituency of Ekiti State, Nigeria, taking office on 30 June 2009. He is a
member of the Action Congress (AC) party.
</item 22>

<item 23>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 23>

<item 24>
Nigeria
Nigeria is divided into thirty-six states and one Federal Capital Territory, which are further sub-divided into 774 Local Government Areas (LGAs). The plethora
of states, of which there were only three at independence, reflect the country's tumultuous history and the difficulties of managing such a heterogeneous
national entity at all levels of government. In some contexts, the states are aggregated into six geopolitical zones: North West, North East, North Central,
South East, South South, and South West.
</item 24>

<item 25>
Jonathan Lippman
Jonathan Lippman (born May 19, 1945) is an American jurist who served as Chief Judge of the New York Court of Appeals from 2009 through 2015. He is currently Of
Counsel in the Litigation & Trial Department of Latham & Watkins’ New York office.
</item 25>

<item 26>
List of sitting judges of the Supreme Court of India
This is a list of judges of the Supreme Court of India, the highest court in the Republic of India. The list is ordered according to seniority. There are
currently 25 judges (including Chief Justice of India) against a maximum possible strength of 31. As per the Constitution of India, judges of the Supreme Court
retire at age 65.
</item 26>

<item 27>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 27>

<item 28>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 28>

<item 29>
Nigeria
Nigeria is often referred to as the ``Giant of Africa '', owing to its large population and economy. With 186 million inhabitants, Nigeria is the most populous
country in Africa and the seventh most populous country in the world. Nigeria has the third - largest youth population in the world, after India and China, with
more than 90 million of its population under age 18. The country is viewed as a multinational state as it is inhabited by over 500 ethnic groups, of which the
three largest are the Hausa, Igbo and Yoruba; these ethnic groups speak over 500 different languages and are identified with a wide variety of cultures. The
official language is English. Nigeria is divided roughly in half between Christians, who live mostly in the southern part of the country, and Muslims, who live
mostly in the north. A minority of the population practise religions indigenous to Nigeria, such as those native to the Igbo and Yoruba ethnicities.
</item 29>

<item 30>
Qi Jinli
Qi Jinli (; born September 1959) is a Chinese politician who spent most of his career in Henan province. As of December 2014 he was under investigation by the
Communist Party's anti-corruption agency. Previously he served as the Communist Party Secretary of Kaifeng, Deputy Communist Party Secretary and Vice-Mayor of
Luohe, and Deputy Communist Party Secretary of Zhengzhou.
</item 30>

<item 31>
Punjab and Haryana High Court
Designation Name Court No Chief Justice Krishna Murari Justice Ajay Kumar Mittal Justice Surya Kant Justice T.P.S. Mann Justice Mahesh Grover Justice Rajesh
Bindal 7 Justice M.M. Singh Bedi 8 Justice A.B. Chaudhari 9 Justice Rakesh Kumar Jain 13 Justice Jaswant Singh 14 Justice Daya Chaudhary 10 Justice Rajan Gupta
50 Justice Ajay Tewari 29 Justice Jitendra Chauhan 12 Justice Augustine George Masih 51 Justice Ritu Bahri 22 Justice Rajiv Narain Raina 25 Justice Tejinder
Singh Dhindsa 53 Justice Gurmeet Singh Sandhawalia 15 Justice Rekha Mittal 21 Justice Inderjit Singh 63 Justice Amol Rattan Singh 55 Justice Anita Chaudhry 58
Justice Fateh Deep Singh 16 Justice Jaspal Singh 23 Justice Surinder Gupta 19 Justice Sudip Ahluwalia 52 Justice Harinder Singh Sidhu 17 Justice Arun Palli 26
Justice Kuldip Singh 20 Justice Lisa Gill 61 Justice B.S.
</item 31>

<item 32>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 32>

<item 33>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 33>

<item 34>
Nigeria
Nigeria is often referred to as the "Giant of Africa", owing to its large population and economy. With approximately 182 million inhabitants, Nigeria is the
most populous country in Africa and the seventh most populous country in the world. Nigeria has one of the largest populations of youth in the world. The
country is viewed as a multinational state, as it is inhabited by over 500 ethnic groups, of which the three largest are the Hausa, Igbo and Yoruba; these
ethnic groups speak over 500 different languages, and are identified with wide variety of cultures. The official language is English. Nigeria is divided roughly
in half between Christians, who live mostly in the southern part of the country, and Muslims in the northern part. A minority of the population practise
religions indigenous to Nigeria, such as those native to Igbo and Yoruba peoples.
</item 34>

<item 35>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 35>

<item 36>
Indian High Courts Act 1861
In every High Court, there is a Chief Justice and many other judges whose number is defined by the President of India.
</item 36>

<item 37>
Not Too Young To Run
The bill was first read at Nigeria's House of Representatives and was passed with votes of (86 - 10) in Senate on July 26, 2017 and 261 - 23 in House of
Representatives on July 27, 2017. The bill passed first and second reading in Nigeria's Parliament and was presented to Committee on Constitutional Review. For
any constitutional amendments to become a law in Nigeria, the amendments needed to be presented to all the House of Assemblies of 36 states of federation and
not less than 24 states are expected to vote Yes to the amendments. It was reported by 33 house of assemblies in Nigeria voted Yes, except Zamfara, Lagos and
Kano. The bill was rejected by Taraba State of Assembly initially, but, was reversed after the group made a press release inaugurating the Taraba House of
Assembly into the Hall of Shame. On February 16, 2018, the conveners gave the Nigeria Parliaments and their president 30days ultimatum to conclude the processes
of passage and signing of the bill into law.
</item 37>

<item 38>
Juca de Oliveira
Juca de Oliveira (born José de Oliveira Santos; March 16, 1935 in Itapira, São Paulo, Brazil) is a Brazilian actor.
</item 38>

<item 39>
Honour Gombami
Honour Gombami (born 9 January 1983, in Gwanda) is a Zimbabwean football player. He is a member of the Zimbabwe national football team.
</item 39>

<item 40>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 40>

<item 41>
Rule of law
All government officers of the United States, including the President, the Justices of the Supreme Court, state judges and legislators, and all members of
Congress, pledge first and foremost to uphold the Constitution. These oaths affirm that the rule of law is superior to the rule of any human leader. At the same
time, the federal government has considerable discretion: the legislative branch is free to decide what statutes it will write, as long as it stays within its
enumerated powers and respects the constitutionally protected rights of individuals. Likewise, the judicial branch has a degree of judicial discretion, and the
executive branch also has various discretionary powers including prosecutorial discretion.
</item 41>

<item 42>
States of Nigeria
The Federal Capital Territory was established in 1991. In 1987 two new states were established, followed by another nine in 1991, bringing the total to 30. The
latest change, in 1996, resulted in the present number of 36 states.
</item 42>

<item 43>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 43>

<item 44>
Jeju (woreda)
Jeju is one of the woredas in the Oromia Region of Ethiopia. Part of the Arsi Zone, Jeju is bordered by Dodotana Sire to the west, the Misraq Shewa Zone to the
north, Merti to the east, and Sude to the south. Its administrative centre is Arboye, located 168 kilometres southeast of Addis Ababa. Other towns in this
woreda include Bolo.
</item 44>

<item 45>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 45>

<item 46>
Abu Bakr Atiku
Abu Bakr Atiku dan Shehu was born to the second wife of Usman dan Fodio in 1782. He was involved, as were all his siblings, in studies directed by his father in
Degel until the family and some followers were exiled in 1804. Like his brother Muhammed Bello and his sister Nana Asma’u, he dedicated significant part of his
early years to study and wrote poetry, history, and on Islamic studies. Many of his works of history and poetry survive and are considered key texts of the era.
</item 46>

<item 47>
Sokoto North
Sokoto North is a Local Government Area in Sokoto State, Nigeria. Its headquarters are in the state capital of Sokoto.
</item 47>

<item 48>
Ye Rongguang
Ye Rongguang (; born October 3, 1963 in Wenzhou, Zhejiang) is a retired Chinese chess Grandmaster, who in 1990, became the first ever Chinese player to gain the
Grandmaster title. He was for more than ten years the coach of women's world chess champion Zhu Chen. He lives in the Netherlands, and was appointed
Vice-Chairman of the Netherlands Chinese Photographic Society.
</item 48>

<item 49>
Abubakar Ibn Umar Garba
Abubakar Ibn Umar Garbai El-Kanemi of Borno (born 1957) is the Shehu, or traditional ruler, of the Borno Emirate in northeast Nigeria.
</item 49>

<item 50>
Demsa
Demsa is a Local Government Area of Adamawa State, Nigeria with headquarters located in Demsa. Demsa lies on the Benue River. Population is 180,251. It is
inhabited by ethnic groups such as the Bachama, Batta, Yandang, Bille, Mbula, Maya, Bare and fulani.
</item 50>

<item 51>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 51>

<item 52>
Ion Dincă
Born in Cobia, Dâmboviţa County, in 1947, he moved to Făgăraş, where he worked as a lathe machinist at Nitramonia company, also joining the Romanian Communist
Party. He graduated from two military academies, and in 1968, he was named a military adviser of the president and deputy of the Military Department of the
Central Committee, in charge with Internal Affairs, State Security, Justice and the prosecutor's office.
</item 52>

<item 53>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the expressway to Kaduna.
</item 53>

<item 54>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 54>

<item 55>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 55>

<item 56>
Supreme Court of India
As per the Constitution, as held by the court in the Three Judges' Cases -- (1982, 1993, 1998), a judge is appointed to the Supreme Court by the President of
India on the recommendation of the collegium -- a closed group of the Chief Justice of India, the four most senior judges of the court and the senior-most judge
hailing from the high court of a prospective appointee. This has resulted in a Memorandum of Procedure being followed, for the appointments.
</item 56>

<item 57>
Prote Poker
Prote Poker (born 1952) is a former Utshmau (chief) of the Mushuau Innu First Nation in the Canadian province of Newfoundland and Labrador, who served between
2007 and 2010. He was selected by the Mushuau Innu in May 2007, replacing the incumbent Utshmau Simon Pokue. He championed an alcohol ban in the community,
which was approved in 2008. He was defeated by Simeon Tshakapesh when he ran for re-election in March 2010. He and others later launched a lawsuit alleging that
the election was tainted, including the use of alcohol to buy votes. Tshakapesh denied the allegations.
</item 57>

<item 58>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 58>

<item 59>
Kangaroo court
The term kangaroo court is often erroneously believed to have its origin from Australia's courts while it was a penal colony. However, the first published
instance of the term is from an American source in the year 1853. Some sources suggest that it may have been popularized during the California Gold Rush of
1849, along with mustang court, as a description of the hastily carried - out proceedings used to deal with the issue of claim jumping miners. Ostensibly the
term comes from the notion of justice proceeding ``by leaps '', like a kangaroo -- in other words,`` jumping over'' (intentionally ignoring) evidence that would
be in favour of the defendant. Another possibility is that the phrase could refer to the pouch of a kangaroo, meaning the court is in someone's pocket. The
phrase is popular in the UK, US, Australia and New Zealand and is still in common use.
</item 59>

<item 60>
Flora Shaw, Lady Lugard
Flora Louise Shaw, DBE (born 19 December 1852 -- 25 January 1929), was a British journalist and writer. She is credited with having coined the name ``Nigeria
''.
</item 60>

<item 61>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the road to Kaduna State.
</item 61>

<item 62>
Chief Justice of India
Article 124 (4) of Constitution of India lays down the procedure for removal of a Judge of Supreme Court which is applicable to Chief Justice as well. Once
appointed, the Chief Justice remains in the office until the age of 65 years. He can be removed only through a process of impeachment by Parliament as follows:
</item 62>

<item 63>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 63>

<item 64>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 64>

<item 65>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 65>

<item 66>
John Kodwo Amissah
John Kodwo Amissah (November 27, 1922 – September 22, 1991) was a Ghanaian prelate of the Catholic Church who served as Archbishop of Cape Coast from 1959 until
his death.
</item 66>

<item 67>
Rwang Pam Stadium
Rwang Pam Stadium is a multi-use stadium in Jos, Nigeria. It is used mostly for football matches and is the home stadium of Jos teams JUTH F.C., Plateau United
and Mighty Jets. The stadium has a capacity of 15,000 spectators.
</item 67>

<item 68>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 68>

<item 69>
Kōkoku
Kōkoku (興国) was a Japanese era of the Southern Court during the Era of Northern and Southern Courts after Engen and before Shōhei, lasting from April 1340 to
December 1346. The emperor in Kyoto was . Go-Kōgon's Southern Court rival in Yoshino during this time-frame was .
</item 69>

<item 70>
Opuwo
Opuwo is the capital of the Kunene Region in north-western Namibia. The town is situated about 720 km north-northwest from the capital Windhoek, and has a
population of 7,500.
</item 70>

<item 71>
Gera (woreda)
Gera is one of the woredas in the Oromia Region of Ethiopia. It is named after the former Kingdom of Gera, whose territory was approximately the same as the
modern woreda. Part of the Jimma Zone, Gera is bordered on the south by the Gojeb River which separates it from the Southern Nations, Nationalities and Peoples
Region, on the northwest by Sigmo, on the north by Setema, on the northeast by Gomma, and on the east by Seka Chekorsa. The administrative center of this woreda
is Chira; other towns in Gera include Cheriko and Dusta.
</item 71>

<item 72>
Michael J. Barron
Michael J. Barron (born 1933) is the former chief judge of the Milwaukee County Circuit Court and a former member of the Wisconsin State Assembly.
</item 72>

<item 73>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 73>

<item 74>
Jerome Quinn
Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board
of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
</item 74>

<item 75>
XRCO Award
The XRCO Awards are given by the American X-Rated Critics Organization annually to people working in adult entertainment and it is the only adult industry
awards show reserved exclusively for industry members.
</item 75>

<item 76>
Innocenzo Ferrieri
Innocenzo Ferrieri (1810–1887) was an Italian cardinal of the Roman Catholic Church. Ferrieri was appointed Titular Archbishop of Side on 4 October 1847. He was
elevated to Cardinal on 13 March 1868 by Pope Pius IX and appointed Cardinal-Priest of the Cardinal Titular Church of Santa Cecilia on 24 September 1868.
</item 76>

<item 77>
Esther Ibanga
Esther Ibanga (born 31 March 1961) is a Nigerian pastor and founder of the "Women Without Walls Initiative". She won the 32nd Niwano Peace Prize for promoting
peace among people of different ethnic groups and religions in Jos, Nigeria.
</item 77>

<item 78>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 78>

<item 79>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 79>

<item 80>
Amaimo
Amaimo is an autonomous rural town located in Imo State, southeastern Nigeria. It is located near the city of Owerri. Amaimo is located in the North East of
Ikeduru Local Government Area. It is bounded on the North by Ehime in Mbano LGA, on the South and East by Ugiri-Ike and Ahiazu in Mbaise; on the North-West by
Inyishi and Eziama in Ikeduru LGA and on the South-West by Amakaohia Ikeduru.
</item 80>

<item 81>
United States district court
As of 2010, there were 678 authorized district court judgeships. A study put forth by Brennan Center for Justice at New York University of Law found that under
the Obama administration and especially in the year 2009 there have been a ``uniquely high ''number of vacancies in Federal Court, averaging 60 or more from the
years 2009 to 2013. The Obama administration has blamed Senate Republicans for opposing (and therefore, not confirming) presidential nominations, while the
Republicans say Obama has been slow to nominate.
</item 81>

<item 82>
Orezi
Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna"
in 2013.
</item 82>

<item 83>
Tebesa Nemine
Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12
gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
</item 83>

<item 84>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 84>

<item 85>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 85>

<item 86>
Chief Justice of the United States
The Chief Justice of the United States is the chief judge of the Supreme Court of the United States. As such, he is head of the United States federal court
system, which functions as the judicial branch of the nation's federal government. The Chief Justice is one of nine Supreme Court justices; the other eight have
the title Associate Justice.
</item 86>

<item 87>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 87>

<item 88>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 88>

<item 89>
Xiao Zixian
Xiao Zixian (, 489–537), courtesy name Jingyang (景陽), formally Viscount Jiao of Ningdu (寧都驕子), was a historian and author, best known for producing the "Book of
Qi".
</item 89>

<item 90>
States of Nigeria
Date Events Map 1960 - 1963 At the time of independence in 1960, Nigeria was a Federal State of three Regions: Northern, Western, and Eastern. Additionally,
provinces, which were a legacy of colonial times, remained extant until they were abolished in 1976. 1963 - 1967 In 1963, two provinces were detached from the
Western Region to form the new Mid-Western Region. 1967 - 1976 In 1967, the regions were replaced by 12 states due to a military decree; only the former
Mid-Western Region escaped division, and formed a single state following the restructuring. From 1967 to 1970 the areas of Mid-Western State and the Eastern
Region attempted to secede, as a nation called Biafra during the Nigerian civil war. 1976 - 1987 In 1976, seven new states were created, making 19 altogether.
1987 - 1991 During this period, there were 21 states and later, Abuja, the Federal Capital Territory. 1991 - 1996 During this period, there were 30 states and
the Federal Capital Territory.
</item 90>

<item 91>
Police
In 1566, the first police investigator of Rio de Janeiro was recruited. By the 17th century, most captaincies already had local units with law enforcement
functions. On July 9, 1775 a Cavalry Regiment was created in the state of Minas Gerais for maintaining law and order. In 1808, the Portuguese royal family
relocated to Brazil, because of the French invasion of Portugal. King João VI established the "Intendência Geral de Polícia" (General Police Intendancy) for
investigations. He also created a Royal Police Guard for Rio de Janeiro in 1809. In 1831, after independence, each province started organizing its local
"military police", with order maintenance tasks. The Federal Railroad Police was created in 1852.
</item 91>

<item 92>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 92>

<item 93>
Richard Bowie
Bowie served as chief judge of the Maryland Court of Appeals from 1861 to 1867. In 1863, he was detained by Confederate general J.E.B. Stuart near Rockville,
Maryland, but was released soon thereafter. He later served as chief judge of the sixth judicial circuit of Maryland, and as such also an associate judge of the
court of appeals of Maryland, from November 7, 1871 until his death near Rockville. He is interred in Rockville Cemetery.
</item 93>

<item 94>
States of Nigeria
A Nigerian State is a federated political entity, which shares sovereignty with the Federal Government of Nigeria, There are 36 States in Nigeria, which are
bound together by a federal agreement. There is also a territory called the Federal Capital Territory (FCT), which is not a state, but a territory, under the
direct control of the Federal Government. The States are further divided into a total of 774 Local Government Areas. Under the Nigerian Constitution, states
have the power to ratify constitutional amendments.
</item 94>

<item 95>
Ole Wehus
Ole Wehus (25 June 1909 – 10 March 1947) was a Norwegian police official and member of the fascist party Nasjonal Samling who was sentenced to death penalty and
executed in 1947. He was born in Kristiansand. During the occupation of Norway by Nazi Germany he was appointed as a police officer for the Statspolitiet (State
Police, STAPO), from the spring of 1942 until the end of the war. He served most of the period in Kristiansand, where he cooperated with the Gestapo at their
local headquarters, known as Arkivet.
</item 95>

<item 96>
Margaret Doherty
Margaret Doherty (born c. 1951) is an American politician and a Democratic member of the Oregon House of Representatives representing District 35 since her
September 21, 2009 appointment by Multnomah and Washington County Commissioners to fill the vacancy caused by the resignation of Larry Galizio.
</item 96>

<item 97>
Julio Maglione
Julio César Maglione (born November 14, 1935 in Montevideo, Uruguay) is a member of the International Olympic Committee (IOC) from Uruguay. He has been an IOC
member since 1996.
</item 97>

<item 98>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 98>

<item 99>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 99>

<item 100>
1880 New York state election
The 1880 New York state election was held on November 2, 1880, to elect the Chief Judge of the New York Court of Appeals, as well as all members of the New York
State Assembly.
</item 100>
=== END ITEM id=56014839a43641a8 ===
