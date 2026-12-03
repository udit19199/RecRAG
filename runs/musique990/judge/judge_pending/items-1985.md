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

=== ITEM id=d338e5e717198135 ===
Gold sentences and facts:
Sentence 0: The fourth section, with orange page borders, includes the actual response guides. Each of the 62 guides provides safety recommendations and directions on how to proceed during the initial response phase (first thirty minutes) of the incident. It includes ``health ''and`` fire or explosion'' potential hazard information (with the more dangerous hazard listed first). For example, ``the material gives off irritating vapors, easily ignited by heat, reactive with water '';`` highly toxic, may be fatal if inhaled, swallowed or absorbed through skin''; etc.
  Fact 0.0: The fourth section, with orange page borders, includes the actual response guides.
  Fact 0.1: There are 62 response guides.
  Fact 0.2: Each guide provides safety recommendations.
  Fact 0.3: Each guide provides directions on how to proceed during the initial response phase (first thirty minutes) of the incident.
  Fact 0.4: The guides include 'health' and 'fire or explosion' potential hazard information.
  Fact 0.5: The potential hazard information lists the more dangerous hazard first.
  Fact 0.6: One example is 'the material gives off irritating vapors, easily ignited by heat, reactive with water'.
  Fact 0.7: Another example is 'highly toxic, may be fatal if inhaled, swallowed or absorbed through skin'.
Sentence 1: London broil is a beef dish made by broiling marinated beef, then cutting it across the grain into thin strips. Despite its name, the dish and the terminology are North American, not British.
  Fact 1.0: London broil is a beef dish made by broiling marinated beef.
  Fact 1.1: London broil is made by cutting the broiled beef across the grain into thin strips.
  Fact 1.2: Despite its name, London broil is North American, not British.
  Fact 1.3: The terminology of London broil is North American, not British.

Retrieved items:
<item 1>
Emergency Management Institute
EMI develops courses and implements training delivery systems to include residential onsite training; offsite delivery in partnership with Emergency Management
training systems, colleges, and universities; and technology-based mediums to conduct individual training courses for Emergency Management and Response
personnel across the United States.
</item 1>

<item 2>
Royal Dublin Fusiliers
The Royal Dublin Fusiliers was an Irish infantry Regiment of the British Army created in 1881, one of eight Irish regiments raised and garrisoned in Ireland,
with its home depot in Naas. The Regiment was created by the amalgamation of two British Army regiments in India, the Royal Bombay Fusiliers and Royal Madras
Fusiliers, with Dublin and Kildare militia units as part of the Childers Reforms that created larger regiments and linked them with "Regimental Districts". Both
regular battalions of the Regiment fought in the Second Boer War. In the First World War, a further six battalions were raised and the regiment saw action on
the Western Front, the Mediterranean, and the Middle East. In the course of the war three Victoria Cross were awarded.
</item 2>

<item 3>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 3>

<item 4>
United States Medical Licensing Examination
USMLE Step 2 is designed to assess whether medical school students or graduates can apply medical knowledge, skills and understanding of clinical science
essential for provision of patient care under supervision. US medical students typically take Step 2 during the fourth year of medical school. Step 2 is further
divided into two separate exams:
</item 4>

<item 5>
Commissioner of Transport for London
The Commissioner of Transport for London has management responsibility for Transport for London (TfL) and hence for the transport system throughout the City of
London and Greater London in the United Kingdom. TfL is controlled by a board whose members are appointed by the Mayor of London, who also chairs the Board. The
Commissioner reports to the board and leads a management team with individual functional responsibilities.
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
Questioned document examination
The American Society for Testing and Materials, International (ASTM) publishes standards for many methods and procedures used by FDEs. E30. 02 was the ASTM
subcomittee for Questioned Documents. These guides were under the jurisdiction of ASTM Committee E30 on Forensic Sciences and the direct responsibility of
Subcommittee E30. 02 on Questioned Documents. The ASTM Questioned Document Section has been disbanded.
</item 7>

<item 8>
ISO 3166-2:BR
ISO 3166-2:BR is the entry for Brazil in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 8>

<item 9>
Death Unexplained
Death Unexplained is a British documentary series about the investigation of deaths in West London. It was shown on BBC One in February 2012 and follows coroner
Alison Thompson, pathologists and other staff who deal with over 4,000 cases per year. The team works in co-operation with her to determine the cause of
initially unexplained deaths which occur in her jurisdiction. Each episode is 40 minutes long.
</item 9>

<item 10>
Filet-O-Fish
As of December 2014, the Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 10>

<item 11>
Bodyguard (British TV series)
Bodyguard Genre Drama Political thriller Created by Jed Mercurio Written by Jed Mercurio Directed by Thomas Vincent John Strickland Starring Richard Madden
Keeley Hawes Composer (s) Ruth Barrett Ruskin Williamson Country of origin United Kingdom Original language (s) English No. of series No. of episodes 6 (list of
episodes) Production Executive producer (s) Simon Heath Jed Mercurio Elizabeth Kilgarriff Producer (s) Priscilla Parish Eric Coulter Production location (s)
London, UK Cinematography John Lee Editor (s) Steve Singleton (ep 1 -- 3) Andrew John McClelland (ep 4 -- 6) Running time 56 -- 75 minutes Production company
(s) World Productions Distributor ITV Studios Global Entertainment Release Original network BBC One Picture format 1080i Audio format Stereo Original release 26
August 2018 (2018 - 08 - 26) -- present External links BBC Website Production website
</item 11>

<item 12>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 12>

<item 13>
London
London is one of the leading tourist destinations in the world and in 2015 was ranked as the most visited city in the world with over 65 million visits. It is
also the top city in the world by visitor cross-border spending, estimated at US$20.23 billion in 2015 Tourism is one of London's prime industries, employing
the equivalent of 350,000 full-time workers in 2003, and the city accounts for 54% of all inbound visitor spend in UK. As of 2016 London is rated as the world
top ranked city destination by TripAdvisor users.
</item 13>

<item 14>
Hertfordshire Fire and Rescue Service
The Service Headquarters is located in Hertford whilst the Training and Development Centre and Fire Control Centre are located in Stevenage. It is administered
by a Fire Authority which is an internal part of Hertfordshire County Council. The Chief Fire Officer is Darryl Keen, assisted by Deputy Chief Fire Officer
Chris Bigland.
</item 14>

<item 15>
Insurance in the United Kingdom
Insurance in the United Kingdom, particularly long - term insurance, is divided into different categories. The categorisation is currently set out in sections
333B, and 431B to 431F of the Income and Corporation Taxes Act 1988 (ICTA) with each category of business given a different tax treatment. The Chartered
Insurance Institute is a prominent professional group first chartered in 1913 The Financial Services Authority was formed in 2001 as the regulator. In 2013 the
Financial Services Authority was dissolved and financial regulation was instead placed with the Financial Conduct Authority and Prudential Regulation Authority.
</item 15>

<item 16>
Live in the UK 2008
Live in the UK 2008 is a live album by American rock band Paramore. The album is limited edition, with only a small number released featuring 3 live
performances in Manchester, Brixton and Birmingham. It is believed that only 1000 copies of this release were made. Originally, there was going to be an option
at each of the concerts to choose which live album could be bought. This was changed to only the Manchester live album being available at each of the dates.
Brixton and Birmingham live albums had to be bought by February 5.
</item 16>

<item 17>
Harare North
After a decade of emigration, Zimbabweans now refer to London as Harare North. The novel being political, the title alludes to
</item 17>

<item 18>
Bodies: The Exhibition
The exhibit is set up so that one starts at the skeletal system, and more layers (muscular, nervous, circulatory, digestive, respiratory, urinary, and
reproductive systems; as well as fetal development and the treated body) are added in successive rooms. Containing about twenty bodies in total, each exhibition
uses real human bodies that have been preserved permanently by a process called ``polymer preservation ''(commonly referred to as`` plastination'') so that they
will not decay. This exhibition is organized by the publicly traded corporation, Premier Exhibitions Incorporated, which also staged Bodies Revealed first in
Seoul, South Korea and more recently in the US. The company received the cadavers for research from the Chinese government, who donated them because all the
bodies at the time of death had no close next of kin or immediate families to claim the bodies. The dissections took place at the Dalian University in Liaoning,
China and the resulting specimens were leased to Premier Exhibitions for the five - year duration of the show.
</item 18>

<item 19>
Public Health Agency of Canada
The Public Health Agency of Canada (French: Agence de la santé publique du Canada) is an agency of the Government of Canada that is responsible for public
health, emergency preparedness, and response and infectious and chronic disease control and prevention. It was formed by Order in Council in 2004 and
subsequently by legislation that came into force December 15, 2006 and it is member of the Federal Health Portfolio (along with Health Canada, the Canadian
Institute of Health Research, and other organizations).
</item 19>

<item 20>
Humanitarian civic assistance activities
In the United States Department of Defense, Humanitarian Civic Assistance (HCA) is relief and development activities that take place in the context of an
overseas military exercise, training or operation. Under the HCA program, U.S. military personnel participating in overseas deployments carry out humanitarian
activities such as road and school construction, vaccination of children and animals, and well-digging. HCA programs are often executed with the involvement of
host-country civilian and military personnel. U.S. National Guard or reserve units are involved in many HCA activities.
</item 20>

<item 21>
1973 oil crisis
In response to American aid to Israel, on October 16, 1973, OPEC raised the posted price of oil by 70%, to $5.11 a barrel. The following day, oil ministers
agreed to the embargo, a cut in production by five percent from September's output and to continue to cut production in five percent monthly increments until
their economic and political objectives were met. On October 19, Nixon requested Congress to appropriate $2.2 billion in emergency aid to Israel, including $1.5
billion in outright grants. George Lenczowski notes, "Military supplies did not exhaust Nixon's eagerness to prevent Israel's collapse...This [$2.2 billion]
decision triggered a collective OPEC response." Libya immediately announced it would embargo oil shipments to the United States. Saudi Arabia and the other Arab
oil-producing states joined the embargo on October 20, 1973. At their Kuwait meeting, OAPEC proclaimed the embargo that curbed exports to various countries and
blocked all oil deliveries to the US as a "principal hostile country".
</item 21>

<item 22>
ISO 3166-2:BE
ISO 3166-2:BE is the entry for Belgium in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 22>

<item 23>
Animal's People
"Try to imagine for a moment what it must be like to be the people of Bhopal who have lived for twenty plus years watching family and friends die, descend into
madness or give birth to stillborn babies. "Animal's People", the latest offering from Indian author Indra Sinha available from Simon & Schuster Canada, does
just that."
</item 23>

<item 24>
London
Transport is one of the four main areas of policy administered by the Mayor of London, however the mayor's financial control does not extend to the longer
distance rail network that enters London. In 2007 he assumed responsibility for some local lines, which now form the London Overground network, adding to the
existing responsibility for the London Underground, trams and buses. The public transport network is administered by Transport for London (TfL) and is one of
the most extensive in the world.
</item 24>

<item 25>
77th Infantry Division (United Kingdom)
The 77th Infantry Division of the British Army was formed during the Second World War, from the re-organisation of the Devon and Cornwall County Division.
During its existence the division changed roles several times. On 20 December 1942, it became the 77th Infantry (Reserve) Division, training recruits in
infantry and armoured warfare. New recruits to the army were assigned to the 77th to complete their training.
</item 25>

<item 26>
Pesticide
Three other efforts to improve regulation of international pesticide trade are the United Nations London Guidelines for the Exchange of Information on Chemicals
in International Trade and the United Nations Codex Alimentarius Commission.[citation needed] The former seeks to implement procedures for ensuring that prior
informed consent exists between countries buying and selling pesticides, while the latter seeks to create uniform standards for maximum levels of pesticide
residues among participating countries. Both initiatives operate on a voluntary basis.
</item 26>

<item 27>
Qualification types in the United Kingdom
RQF / CQFW level FHEQ level SCQF level EQF level Example qualification 8 8 12 8 Doctoral degree 7 7 11 7 Master's degree 6 6 10 6 Bachelor's degree with honours
9 Non-honours bachelor's degree 5 5 8 5 Higher National Diploma 7 Higher National Certificate N / A 6 A-level N / A 5 GCSE (grades A * -- C) N / A GCSE (grades
D-G) Entry E3 N / A Skills for Life E2 N / A N / A E1 N / A N / A
</item 27>

<item 28>
Challenge 21
Challenge 21 and Challenge 25 are part of a scheme in the United Kingdom, introduced by the British Beer and Pub Association (BBPA), with the intention of
preventing young people gaining access to age restricted products including cigarettes and alcoholic beverages. Under the scheme, customers attempting to buy
age - restricted products are asked to prove their age if in the retailer's opinion they look under 21 or 25, even though the minimum age to buy alcohol and
cigarettes in the UK is 18.
</item 28>

<item 29>
Hebrew National
The "Hebrew National Kosher Sausage Factory, Inc.", was founded on East Broadway, on the Lower East Side of Manhattan in 1905. The company was founded by
Theodore Krainin, who emigrated from the Russian Empire in the 1880s. By 1921, the factory was registered as government inspected establishment #552 by the
United States Bureau of Animal Industry with Theodore Krainin as proprietor. Alfred W. McCann writing in a 1921 "Globe and Commercial Advertiser" article cited
Hebrew National as having "higher standards than the law requires." McCann wrote the article during a crusade for commercial food decency standards, in which
the "Globe" was prominent. He wrote, "More power to Krainin and the decency he represents! Such evidence of the kind of citizenship which America should covet
is not to be passed by lightly." Hebrew National "served the Jewish neighborhoods of immigrants from Eastern Europe and Germany and soon developed a favorable
reputation among the other Jewish residents of New York City."
</item 29>

<item 30>
Anaphylaxis
In those in whom the cause is known and prompt treatment is available, the prognosis is good. Even if the cause is unknown, if appropriate preventative
medication is available, the prognosis is generally good. If death occurs, it is usually due to either respiratory (typically asphyxia) or cardiovascular causes
(shock), with 0.7–20% of cases causing death. There have been cases of death occurring within minutes. Outcomes in those with exercise-induced anaphylaxis are
typically good, with fewer and less severe episodes as people get older.
</item 30>

<item 31>
Embassy of the United Arab Emirates, London
The Embassy of the United Arab Emirates at 1-2 Grosvenor Crescent in the Grosvenor Crescent district of London, is the diplomatic mission of the United Arab
Emirates in the United Kingdom. The UAE also maintains a Consulate, Police Liaison Section & Cultural Attaché's office at 48 Prince's Gate, South Kensington, a
Military Attaché's Office at 6 Queen's Gate Terrace, South Kensington and a Health Section at 71 Harley Street, Marylebone.
</item 31>

<item 32>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 32>

<item 33>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 33>

<item 34>
Employment Standards Act of British Columbia
The Employment Standards Act of British Columbia (Canada), is legislation enacted by the provincial government of British Columbia to protect the rights of
working people. Sections within the act outline the employers responsibility to their employees, notably things such as minimum wage, meal breaks, and parental
leave. The act also works to protect residents of the province by preventing employment discrimination.
</item 34>

<item 35>
New York City
The FDNY headquarters is located at 9 MetroTech Center in Downtown Brooklyn, and the FDNY Fire Academy is located on Randalls Island. There are three Bureau of
Fire Communications alarm offices which receive and dispatch alarms to appropriate units. One office, at 11 Metrotech Center in Brooklyn, houses
Manhattan/Citywide, Brooklyn, and Staten Island Fire Communications. The Bronx and Queens offices are in separate buildings.
</item 35>

<item 36>
Sound an Alarm
Sound an Alarm is a 1962 documentary about the role of the Royal Observer Corps during the event of a nuclear attack on the United Kingdom. It was also made in
1971.
</item 36>

<item 37>
Iron response element
In molecular biology, the iron response element or iron - responsive element (IRE) is a short conserved stem - loop which is bound by iron response proteins
(IRPs, also named IRE - BP or IRBP). The IRE is found in UTRs (untranslated regions) of various mRNAs whose products are involved in iron metabolism. For
example, the mRNA of ferritin (an iron storage protein) contains one IRE in its 5 'UTR. When iron concentration is low, IRPs bind the IRE in the ferritin mRNA
and cause reduced translation rates. In contrast, binding to multiple IREs in the 3' UTR of the transferrin receptor (involved in iron acquisition) leads to
increased mRNA stability.
</item 37>

<item 38>
Endangered Species Act of 1973
The question to be answered is whether a listed species will be harmed by the action and, if so, how the harm can be minimized. If harm cannot be avoided, the
project agency can seek an exemption from the Endangered Species Committee, an ad hoc panel composed of members from the executive branch and at least one
appointee from the state where the project is to occur. Five of the seven committee members must vote for the exemption to allow taking (to harass, harm,
pursue, hunt, shoot, wound, kill, trap, capture, or collect, or significant habitat modification, or to attempt to engage in any such conduct) of listed
species.
</item 38>

<item 39>
The Homo Handbook
The Homo Handbook: Getting in Touch with Your Inner Homo: A Survival Guide for Lesbians and Gay Men was published in 1996 by Simon & Schuster's Fireside Books
imprint. Written by comedian Judy Carter, the self-help book for the LGBTQ community won the Lambda Literary Award for Best Humor Book at the 9th Lambda
Literary Awards. The book is a comedic guidebook that addresses issues such as coming out, dating, and dealing with discrimination.
</item 39>

<item 40>
Mother Country: Britain, the Welfare State, and Nuclear Pollution
Mother Country: Britain, the Welfare State, and Nuclear Pollution (1989) is a work of nonfiction by Marilynne Robinson that tells the story of Sellafield, a
government nuclear reprocessing plant located on the coast of the Irish Sea. The book shows how the closest village to Sellafield suffers from death and disease
due to decades of waste and radiation from the plant. "Mother Country" was a National Book Award finalist for Nonfiction in 1989. While on sabbatical in
England, Robinson's interest in the environmental ramifications of the plant began when she discovered a newspaper article detailing its hazards.
</item 40>

<item 41>
Filet-O-Fish
As of December 2014, the US Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 41>

<item 42>
Police
Colquhoun's utilitarian approach to the problem – using a cost-benefit argument to obtain support from businesses standing to benefit – allowed him to achieve
what Henry and John Fielding failed for their Bow Street detectives. Unlike the stipendiary system at Bow Street, the river police were full-time, salaried
officers prohibited from taking private fees. His other contribution was the concept of preventive policing; his police were to act as a highly visible
deterrent to crime by their permanent presence on the Thames. Colquhoun's innovations were a critical development leading up to Robert Peel's "new" police three
decades later.
</item 42>

<item 43>
London broil
London broil is a beef dish made by broiling marinated beef, then cutting it across the grain into thin strips. Despite its name, the dish and the terminology
are North American, not British.
</item 43>

<item 44>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 44>

<item 45>
United States Department of Homeland Security
Customs and Border Protection Federal Emergency Management Agency U.S. Immigration and Customs Enforcement Transportation Security Administration United States
Coast Guard National Protection and Programs Directorate United States Secret Service Federal Law Enforcement Training Center Citizenship & Immigration Services
Ombudsmen Domestic Nuclear Detection Office Management Directorate Office for Civil Rights & Civil Liberties Office of General Counsel Office of Health Affairs
Office of Intelligence & Analysis Office of Legislative Affairs Office of Operations Coordination Office of Partnership & Engagement Office of Policy Office of
Public Affairs Office of the Inspector General Privacy Office Science & Technology Directorate Website www.dhs.gov ``The DHS March ''
</item 45>

<item 46>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 46>

<item 47>
Emergency Response Guidebook
The fourth section, with orange page borders, includes the actual response guides. Each of the 62 guides provides safety recommendations and directions on how
to proceed during the initial response phase (first thirty minutes) of the incident. It includes ``health ''and`` fire or explosion'' potential hazard
information (with the more dangerous hazard listed first). For example, ``the material gives off irritating vapors, easily ignited by heat, reactive with water
'';`` highly toxic, may be fatal if inhaled, swallowed or absorbed through skin''; etc.
</item 47>

<item 48>
London
London is a leading global city, with strengths in the arts, commerce, education, entertainment, fashion, finance, healthcare, media, professional services,
research and development, tourism, and transport all contributing to its prominence. It is one of the world's leading financial centres and has the fifth-or
sixth-largest metropolitan area GDP in the world depending on measurement.[note 3] London is a world cultural capital. It is the world's most-visited city as
measured by international arrivals and has the world's largest city airport system measured by passenger traffic. London is one of the world's leading
investment destinations, hosting more international retailers and ultra high-net-worth individuals than any other city. London's 43 universities form the
largest concentration of higher education institutes in Europe, and a 2014 report placed it first in the world university rankings. According to the report
London also ranks first in the world in software, multimedia development and design, and shares first position in technology readiness. In 2012, London became
the first city to host the modern Summer Olympic Games three times.
</item 48>

<item 49>
Bodies: The Exhibition
The exhibit is set up so that one starts at the skeletal system, and more layers (muscular, nervous, circulatory, digestive, respiratory, urinary, and
reproductive systems; as well as fetal development and the treated body) are added in successive rooms. Containing about twenty bodies in total, each exhibition
uses real human bodies that have been preserved permanently by a process called ``polymer preservation ''so that they will not decay. This exhibition is
organized by the publicly traded corporation, Premier Exhibitions Incorporated, which also staged Bodies Revealed first in Seoul, South Korea and more recently
in the US. The company received the cadavers for research from the Chinese government, who donated them because all the bodies at the time of death had no close
next of kin or immediate families to claim the bodies. The dissections took place at the Dalian University in Liaoning, China and the resulting specimens were
leased to Premier Exhibitions for the five - year duration of the show.
</item 49>

<item 50>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 50>
=== END ITEM id=d338e5e717198135 ===

=== ITEM id=2597d601e7908b6c ===
Gold sentences and facts:
Sentence 0: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 0.0: The county motto is 'Where Illinois Began.'
  Fact 0.1: The county motto is due to the county's role in the state's history.
  Fact 0.2: The county contains the historically important village of Kaskaskia.
  Fact 0.3: Kaskaskia was Illinois's first capital.
Sentence 1: Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
  Fact 1.0: Richard Brantley York was born January 3, 1805.
  Fact 1.1: Richard Brantley York died October 7, 1891.
  Fact 1.2: Richard Brantley York was a Methodist minister and educator.
  Fact 1.3: Richard Brantley York was best known for founding the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina.
  Fact 1.4: Richard Brantley York served as president of Union Institute Academy.
  Fact 1.5: Richard Brantley York founded six schools overall.
Sentence 2: WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
  Fact 2.0: WLUJ is a Christian radio station licensed to Springfield, Illinois.
  Fact 2.1: WLUJ broadcasts on 89.7 MHz FM.
  Fact 2.2: WLUJ is owned by Cornerstone Community Radio.
Sentence 3: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 3.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 3.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 3.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 3.3: The settlement's first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 3.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 3.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 3.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 3.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 3.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 3.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 3.10: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 3.11: Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 3.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 3.13: Kaskaskia continued as the first capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 3.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 3.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 3.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 3.17: Abraham Lincoln and his associates were nicknamed the 'Long Nine.'
  Fact 3.18: The Long Nine had a combined height of 54 feet (16 m).

Retrieved items:
<item 1>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 1>

<item 2>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 2>

<item 3>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 3>

<item 4>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 4>

<item 5>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 5>

<item 6>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 6>

<item 7>
CJRL-FM
CJRL-FM is a Canadian radio station, broadcasting at 89.5 FM in Kenora, Ontario. The station broadcasts an adult contemporary format branded as 89.5 The Lake.
</item 7>

<item 8>
Brantley York
Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the
institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
</item 8>

<item 9>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 9>

<item 10>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 10>

<item 11>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 11>

<item 12>
CHRW-FM
CHRW-FM is a Canadian radio station, broadcasting at 94.9 FM in London, Ontario. It is licensed as a community-based campus radio station by the Canadian
Radio-television and Telecommunications Commission. The station broadcasts from Room 250 of the University Community Centre of the University of Western
Ontario.
</item 12>

<item 13>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 13>

<item 14>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 14>

<item 15>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 15>

<item 16>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 16>

<item 17>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 17>

<item 18>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 18>

<item 19>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 19>

<item 20>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 20>
=== END ITEM id=2597d601e7908b6c ===
