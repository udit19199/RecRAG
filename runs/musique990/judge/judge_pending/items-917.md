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

=== ITEM id=8399acc028e8438c ===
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
The Blitz
Although the intensity of the bombing was not as great as prewar expectations so an equal comparison is impossible, no psychiatric crisis occurred because of
the Blitz even during the period of greatest bombing of September 1940. An American witness wrote "By every test and measure I am able to apply, these people
are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning". People referred to raids as if
they were weather, stating that a day was "very blitzy".:75,261 However, another American who visited Britain, the publisher Ralph Ingersoll, wrote soon after
the Blitz eased on 15 September that:
</item 1>

<item 2>
United States Department of Homeland Security
Customs and Border Protection Federal Emergency Management Agency U.S. Immigration and Customs Enforcement Transportation Security Administration United States
Coast Guard National Protection and Programs Directorate United States Secret Service Federal Law Enforcement Training Center Citizenship & Immigration Services
Ombudsmen Domestic Nuclear Detection Office Management Directorate Office for Civil Rights & Civil Liberties Office of General Counsel Office of Health Affairs
Office of Intelligence & Analysis Office of Legislative Affairs Office of Operations Coordination Office of Partnership & Engagement Office of Policy Office of
Public Affairs Office of the Inspector General Privacy Office Science & Technology Directorate Website www.dhs.gov ``The DHS March ''
</item 2>

<item 3>
Battle Range
The Battle Range is a subrange of the Selkirk Mountains of the Columbia Mountains in southeastern British Columbia, Canada, located between Incomappleux River
and Duncan River south of Battle Brook.
</item 3>

<item 4>
Bodies: The Exhibition
The exhibit is set up so that one starts at the skeletal system, and more layers (muscular, nervous, circulatory, digestive, respiratory, urinary, and
reproductive systems; as well as fetal development and the treated body) are added in successive rooms. Containing about twenty bodies in total, each exhibition
uses real human bodies that have been preserved permanently by a process called ``polymer preservation ''(commonly referred to as`` plastination'') so that they
will not decay. This exhibition is organized by the publicly traded corporation, Premier Exhibitions Incorporated, which also staged Bodies Revealed first in
Seoul, South Korea and more recently in the US. The company received the cadavers for research from the Chinese government, who donated them because all the
bodies at the time of death had no close next of kin or immediate families to claim the bodies. The dissections took place at the Dalian University in Liaoning,
China and the resulting specimens were leased to Premier Exhibitions for the five - year duration of the show.
</item 4>

<item 5>
Somalis
While the distribution of Somalis per country in Europe is hard to measure because the Somali community on the continent has grown so quickly in recent years,
an official 2010 estimate reported 108,000 Somalis living in the United Kingdom. Somalis in Britain are largely concentrated in the cities of London, Sheffield,
Bristol, Birmingham, Cardiff, Liverpool, Manchester, Leeds, and Leicester, with London alone accounting for roughly 78% of Britain's Somali population. There
are also significant Somali communities in Sweden: 57,906 (2014); the Netherlands: 37,432 (2014); Norway: 38,413 (2015); Denmark: 18,645 (2014); and Finland:
16,721 (2014).
</item 5>

<item 6>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 6>

<item 7>
.700 Nitro Express
The .700 Nitro Express (17.8×89mmR) is a big game rifle cartridge made by Holland & Holland, London, England. It was developed in 1988 by Jim Bell and William
Feldstein and built by H&H. Feldstein had tried unsuccessfully to get H&H to build a .600 Nitro Express for him, but they had already ceased production.
However, when Bell and Feldstein produced the entirely new .700 Nitro Express cartridge, they were able to attract the interest of H&H, which was looking for a
new big-bore cartridge. After production began, the backlog of orders was so great that it continued to 2007 and H&H restarted the production of .600 Nitro
Express guns.
</item 7>

<item 8>
Harare North
After a decade of emigration, Zimbabweans now refer to London as Harare North. The novel being political, the title alludes to
</item 8>

<item 9>
Pesticide
Three other efforts to improve regulation of international pesticide trade are the United Nations London Guidelines for the Exchange of Information on Chemicals
in International Trade and the United Nations Codex Alimentarius Commission.[citation needed] The former seeks to implement procedures for ensuring that prior
informed consent exists between countries buying and selling pesticides, while the latter seeks to create uniform standards for maximum levels of pesticide
residues among participating countries. Both initiatives operate on a voluntary basis.
</item 9>

<item 10>
Challenge 21
Challenge 21 and Challenge 25 are part of a scheme in the United Kingdom, introduced by the British Beer and Pub Association (BBPA), with the intention of
preventing young people gaining access to age restricted products including cigarettes and alcoholic beverages. Under the scheme, customers attempting to buy
age - restricted products are asked to prove their age if in the retailer's opinion they look under 21 or 25, even though the minimum age to buy alcohol and
cigarettes in the UK is 18.
</item 10>

<item 11>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 11>

<item 12>
Refugee Act
Coordinator for Refugee Affairs and the Office of Refugee Resettlement. Most important, it established explicit procedures on how to deal with refugees in the
U.S. by creating a uniform and effective resettlement and absorption policy.
</item 12>

<item 13>
British passport
Safe conduct documents, usually notes signed by the monarch, were issued to foreigners as well as English subjects in medieval times. They were first mentioned
in an Act of Parliament, the Safe Conducts Act in 1414. Between 1540 and 1685, the Privy Council issued passports, although they were still signed by the
monarch until the reign of Charles II when the Secretary of State could sign them instead. The Secretary of State signed all passports in place of the monarch
from 1794 onwards, at which time formal records started to be kept.
</item 13>

<item 14>
Canadian Armed Forces
The RCAF and Joint Task Force (North) (JTFN) also maintain at various points throughout Canada's northern region a chain of forward operating locations, each
capable of supporting fighter operations. Elements of CF-18 squadrons periodically deploy to these airports for short training exercises or Arctic sovereignty
patrols.
</item 14>

<item 15>
Death Unexplained
Death Unexplained is a British documentary series about the investigation of deaths in West London. It was shown on BBC One in February 2012 and follows coroner
Alison Thompson, pathologists and other staff who deal with over 4,000 cases per year. The team works in co-operation with her to determine the cause of
initially unexplained deaths which occur in her jurisdiction. Each episode is 40 minutes long.
</item 15>

<item 16>
Government Statistical Service
The Government Statistical Service (GSS) is the community of all civil servants who work in the collection, production and communication of UK official
statistics. It includes not only statisticians, but also economists, social researchers, IT professionals, and secretarial and clerical staff. Members of the
GSS work in the Office for National Statistics, most UK Government departments, and the devolved administrations. The GSS publishes around 2,000 sets of
statistics each year, as well as providing professional advice and
</item 16>

<item 17>
Southern Railway routes west of Salisbury
This article describes the history and operation of the railway routes west of Salisbury built by the London and South Western Railway (LSWR) and allied
companies, which ultimately became part of the Southern Railway in the United Kingdom. Salisbury forms a natural boundary between the Southern Railway core
routes in the counties surrounding London, and the long route connecting with the Devon and Cornwall lines.
</item 17>

<item 18>
United States Medical Licensing Examination
USMLE Step 2 is designed to assess whether medical school students or graduates can apply medical knowledge, skills and understanding of clinical science
essential for provision of patient care under supervision. US medical students typically take Step 2 during the fourth year of medical school. Step 2 is further
divided into two separate exams:
</item 18>

<item 19>
100% English
100% English is a Channel 4 television programme shown in November 2006 in the United Kingdom. It looked at the genetic makeup of English people who considered
themselves to be ethnically English and found that while all had an ethnic makeup similar to people of European descent, a minority discovered genetic markers
from North Africa and the Middle East from several generations before they were born. The presenter was Andrew Graham-Dixon. The test results were interpreted
by DNAPrint Genomics, based in Sarasota, Florida, United States.
</item 19>

<item 20>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 20>

<item 21>
Economic Outlook
Economic Outlook is a quarterly academic journal published by Wiley-Blackwell on behalf of Oxford Economics. The journal was established in 1977. "Economic
Outlook" is a report detailing the forecast over the next five years for all United Kingdom macroeconomic indicators. The journal analyzes UK sectors such as
fiscal policy, the housing market, monetary policy, prices and wages, the labor market, economic activity and consumer demand, among other sectors. "Economic
Outlook" also features regular Feature Articles as well as a general economic assessment and overview of the United States, European and Japanese economies.
</item 21>

<item 22>
Iron response element
In molecular biology, the iron response element or iron - responsive element (IRE) is a short conserved stem - loop which is bound by iron response proteins
(IRPs, also named IRE - BP or IRBP). The IRE is found in UTRs (untranslated regions) of various mRNAs whose products are involved in iron metabolism. For
example, the mRNA of ferritin (an iron storage protein) contains one IRE in its 5 'UTR. When iron concentration is low, IRPs bind the IRE in the ferritin mRNA
and cause reduced translation rates. In contrast, binding to multiple IREs in the 3' UTR of the transferrin receptor (involved in iron acquisition) leads to
increased mRNA stability.
</item 22>

<item 23>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 23>

<item 24>
Big Wood and Little Wood
Big Wood and Little Wood are two patches of woodland in Hampstead Garden Suburb in the London Borough of Barnet. They are a Site of Borough Importance for
Nature Conservation, Grade 1, and a Local Nature Reserve. Big Wood is 7.3 hectares and Little Wood is 1.2 hectares.
</item 24>

<item 25>
ISO 3166-2:AI
ISO 3166-2:AI is the entry for Anguilla in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 25>

<item 26>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 26>

<item 27>
ISO 3166-2:BE
ISO 3166-2:BE is the entry for Belgium in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 27>

<item 28>
SS.11
During the Arab-Israeli War of 1967, the Israeli Army was equipped with a large number of SS.11s supplied by France. SS.11 saw action in 1967 during Six-Day
War, for instance during the battle of Abu-Ageila.
</item 28>

<item 29>
Hamburger Dinner Theater
"Hamburger Dinner Theater" is the fifth episode of the first season of the animated television series "Bob's Burgers". "Hamburger Dinner Theater" originally
aired on the Fox Network in the United States on February 20, 2011.
</item 29>

<item 30>
Royal Dublin Fusiliers
The Royal Dublin Fusiliers was an Irish infantry Regiment of the British Army created in 1881, one of eight Irish regiments raised and garrisoned in Ireland,
with its home depot in Naas. The Regiment was created by the amalgamation of two British Army regiments in India, the Royal Bombay Fusiliers and Royal Madras
Fusiliers, with Dublin and Kildare militia units as part of the Childers Reforms that created larger regiments and linked them with "Regimental Districts". Both
regular battalions of the Regiment fought in the Second Boer War. In the First World War, a further six battalions were raised and the regiment saw action on
the Western Front, the Mediterranean, and the Middle East. In the course of the war three Victoria Cross were awarded.
</item 30>

<item 31>
London
London is one of the leading tourist destinations in the world and in 2015 was ranked as the most visited city in the world with over 65 million visits. It is
also the top city in the world by visitor cross-border spending, estimated at US$20.23 billion in 2015 Tourism is one of London's prime industries, employing
the equivalent of 350,000 full-time workers in 2003, and the city accounts for 54% of all inbound visitor spend in UK. As of 2016 London is rated as the world
top ranked city destination by TripAdvisor users.
</item 31>

<item 32>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 32>

<item 33>
Anthony Bourdain: Parts Unknown
Anthony Bourdain: Parts Unknown is an American travel and food show on CNN which premiered on April 14, 2013. In the show, Anthony Bourdain travels the world
uncovering lesser-known places and exploring their cultures and cuisine. The show won ten Primetime Emmy Awards out of 31 nominations, as well as a 2013 Peabody
Award. The digital series Explore Parts Unknown, an editorial partnership with Roads & Kingdoms, won a Primetime Emmy Award for Outstanding Short Form
Nonfiction or Reality Series. Parts Unknown aired the last collection of episodes on CNN in the autumn of 2018. The series finale, titled "Lower East Side" —
bringing Bourdain's culinary travelogue full circle back to Bourdain's hometown of New York — aired November 11, 2018.
</item 33>

<item 34>
Emergency Management Institute
The Emergency Management Institute (EMI) of the United States Federal Emergency Management Agency serves as the national focal point for the development and
delivery of emergency management training to enhance the capabilities of state, territorial, local, and tribal government officials; volunteer organizations;
FEMA's disaster workforce; other Federal agencies; and the public and private sectors to minimize the impact of disasters and emergencies on the American
public. EMI curricula are structured to meet the needs of this diverse audience with an emphasis on separate organizations working together in all-hazards
emergencies to save lives and protect property. Particular emphasis is placed on governing doctrine such as the National Response Framework (NRF), National
Incident Management System (NIMS), and the National Preparedness Guidelines. EMI is fully accredited by the International Association for Continuing Education
and Training (IACET) and the American Council on Education (ACE). The instruction is based upon the principles of Emergency Management and instructional systems
design, which create a framework within whole communities to reduce vulnerability to hazards and to cope with disasters.
</item 34>

<item 35>
Qualification types in the United Kingdom
RQF / CQFW level FHEQ level SCQF level EQF level Example qualification 8 8 12 8 Doctoral degree 7 7 11 7 Master's degree 6 6 10 6 Bachelor's degree with honours
9 Non-honours bachelor's degree 5 5 8 5 Higher National Diploma 7 Higher National Certificate N / A 6 A-level N / A 5 GCSE (grades A * -- C) N / A GCSE (grades
D-G) Entry E3 N / A Skills for Life E2 N / A N / A E1 N / A N / A
</item 35>

<item 36>
CHRW-FM
CHRW-FM is a Canadian radio station, broadcasting at 94.9 FM in London, Ontario. It is licensed as a community-based campus radio station by the Canadian
Radio-television and Telecommunications Commission. The station broadcasts from Room 250 of the University Community Centre of the University of Western
Ontario.
</item 36>

<item 37>
Bodies: The Exhibition
The exhibit is set up so that one starts at the skeletal system, and more layers (muscular, nervous, circulatory, digestive, respiratory, urinary, and
reproductive systems; as well as fetal development and the treated body) are added in successive rooms. Containing about twenty bodies in total, each exhibition
uses real human bodies that have been preserved permanently by a process called ``polymer preservation ''so that they will not decay. This exhibition is
organized by the publicly traded corporation, Premier Exhibitions Incorporated, which also staged Bodies Revealed first in Seoul, South Korea and more recently
in the US. The company received the cadavers for research from the Chinese government, who donated them because all the bodies at the time of death had no close
next of kin or immediate families to claim the bodies. The dissections took place at the Dalian University in Liaoning, China and the resulting specimens were
leased to Premier Exhibitions for the five - year duration of the show.
</item 37>

<item 38>
Childbirth
substantial degree of cervical effacement and more rapid cervical dilatation from 5 cm until full dilatation for first and subsequent labours. In the US, the
definition of active labour was changed from 3 to 4 cm, to 5 cm of cervical dilation for multiparous women, mothers who had given birth previously, and at 6 cm
for nulliparous women, those who had not given birth before. This was done in an effort to increase the rates of vaginal delivery.Health care providers may
assess a labouring mother's progress in labour by performing a cervical exam to evaluate the cervical dilation, effacement, and station. These factors form the
Bishop score. The Bishop score can also be used as a means to predict the success of an induction of labour.
</item 38>

<item 39>
Emergency Management Institute
EMI develops courses and implements training delivery systems to include residential onsite training; offsite delivery in partnership with Emergency Management
training systems, colleges, and universities; and technology-based mediums to conduct individual training courses for Emergency Management and Response
personnel across the United States.
</item 39>

<item 40>
Meat Corporation of Namibia
Meat Corporation of Namibia, locally known as MeatCo, is a meat processing company headquartered in Windhoek, the capital of Namibia. It is the largest exporter
of prime beef in Namibia.
</item 40>

<item 41>
Mother Country: Britain, the Welfare State, and Nuclear Pollution
Mother Country: Britain, the Welfare State, and Nuclear Pollution (1989) is a work of nonfiction by Marilynne Robinson that tells the story of Sellafield, a
government nuclear reprocessing plant located on the coast of the Irish Sea. The book shows how the closest village to Sellafield suffers from death and disease
due to decades of waste and radiation from the plant. "Mother Country" was a National Book Award finalist for Nonfiction in 1989. While on sabbatical in
England, Robinson's interest in the environmental ramifications of the plant began when she discovered a newspaper article detailing its hazards.
</item 41>

<item 42>
Guam
An infestation of the coconut rhinoceros beetle (CRB), Oryctes rhinoceros, was detected on Guam on September 12, 2007. CRB is not known to occur in the United
States except in American Samoa. Delimiting surveys performed September 13–25, 2007 indicated that the infestation was limited to Tumon Bay and Faifai Beach, an
area of approximately 900 acres (3.6 km2). Guam Department of Agriculture (GDA) placed quarantine on all properties within the Tumon area on October 5 and later
expanded the quarantine to about 2,500 acres (10 km2) on October 25; approximately 0.5 miles (800 m) radius in all directions from all known locations of CRB
infestation. CRB is native to Southern Asia and distributed throughout Asia and the Western Pacific including Sri Lanka, Upolu, Samoa, American Samoa, Palau,
New Britain, West Irian, New Ireland, Pak Island and Manus Island (New Guinea), Fiji, Cocos (Keeling) Islands, Mauritius, and Reunion.
</item 42>

<item 43>
Parental Advisory
The Parental Advisory label (abbreviated PAL) is a warning label first introduced by the Recording Industry Association of America (RIAA) in 1985 and later
adopted by the British Phonographic Industry (BPI) in 2011. It is placed on audio recordings in recognition of excessive profanities or inappropriate
references, with the intention of alerting parents of potentially unsuitable material for younger children. The label was first affixed on physical 33 1 / 3 rpm
records, compact discs and cassette tapes, and it has been included on digital listings offered by online music stores to accommodate the growing popularity of
the latter platform.
</item 43>

<item 44>
The Homo Handbook
The Homo Handbook: Getting in Touch with Your Inner Homo: A Survival Guide for Lesbians and Gay Men was published in 1996 by Simon & Schuster's Fireside Books
imprint. Written by comedian Judy Carter, the self-help book for the LGBTQ community won the Lambda Literary Award for Best Humor Book at the 9th Lambda
Literary Awards. The book is a comedic guidebook that addresses issues such as coming out, dating, and dealing with discrimination.
</item 44>

<item 45>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 45>

<item 46>
Humanitarian civic assistance activities
In the United States Department of Defense, Humanitarian Civic Assistance (HCA) is relief and development activities that take place in the context of an
overseas military exercise, training or operation. Under the HCA program, U.S. military personnel participating in overseas deployments carry out humanitarian
activities such as road and school construction, vaccination of children and animals, and well-digging. HCA programs are often executed with the involvement of
host-country civilian and military personnel. U.S. National Guard or reserve units are involved in many HCA activities.
</item 46>

<item 47>
London
London's most popular sport is football and it has fourteen League football clubs, including five in the Premier League: Arsenal, Chelsea, Crystal Palace,
Tottenham Hotspur, and West Ham United. Among other professional teams based in London include Fulham, Queens Park Rangers, Millwall and Charlton Athletic. In
May 2012, Chelsea became the first London club to win the UEFA Champions League. Aside from Arsenal, Chelsea and Tottenham, none of the other London clubs have
ever won the national league title.
</item 47>

<item 48>
Insurance in the United Kingdom
Insurance in the United Kingdom, particularly long - term insurance, is divided into different categories. The categorisation is currently set out in sections
333B, and 431B to 431F of the Income and Corporation Taxes Act 1988 (ICTA) with each category of business given a different tax treatment. The Chartered
Insurance Institute is a prominent professional group first chartered in 1913 The Financial Services Authority was formed in 2001 as the regulator. In 2013 the
Financial Services Authority was dissolved and financial regulation was instead placed with the Financial Conduct Authority and Prudential Regulation Authority.
</item 48>

<item 49>
Commissioner of Transport for London
The Commissioner of Transport for London has management responsibility for Transport for London (TfL) and hence for the transport system throughout the City of
London and Greater London in the United Kingdom. TfL is controlled by a board whose members are appointed by the Mayor of London, who also chairs the Board. The
Commissioner reports to the board and leads a management team with individual functional responsibilities.
</item 49>

<item 50>
Redcap (TV series)
It starred John Thaw as Sergeant John Mann, a member of the Special Investigation Branch of the Royal Military Police and ran for two series and 26 episodes
between 1964 and 1966. Other actors appearing in the series included Kenneth Colley, Keith Barron, Windsor Davies, David Battley and Allan Cuthbertson. The
series was created by Jack Bell and employed a variety of writers including Roger Marshall, Troy Kennedy-Martin, Jeremy Paul, Robert Holles and Richard Harris.
</item 50>

<item 51>
Hebrew National
The "Hebrew National Kosher Sausage Factory, Inc.", was founded on East Broadway, on the Lower East Side of Manhattan in 1905. The company was founded by
Theodore Krainin, who emigrated from the Russian Empire in the 1880s. By 1921, the factory was registered as government inspected establishment #552 by the
United States Bureau of Animal Industry with Theodore Krainin as proprietor. Alfred W. McCann writing in a 1921 "Globe and Commercial Advertiser" article cited
Hebrew National as having "higher standards than the law requires." McCann wrote the article during a crusade for commercial food decency standards, in which
the "Globe" was prominent. He wrote, "More power to Krainin and the decency he represents! Such evidence of the kind of citizenship which America should covet
is not to be passed by lightly." Hebrew National "served the Jewish neighborhoods of immigrants from Eastern Europe and Germany and soon developed a favorable
reputation among the other Jewish residents of New York City."
</item 51>

<item 52>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 52>

<item 53>
ISO 3166-2:BR
ISO 3166-2:BR is the entry for Brazil in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 53>

<item 54>
Animal's People
"Try to imagine for a moment what it must be like to be the people of Bhopal who have lived for twenty plus years watching family and friends die, descend into
madness or give birth to stillborn babies. "Animal's People", the latest offering from Indian author Indra Sinha available from Simon & Schuster Canada, does
just that."
</item 54>

<item 55>
London
London is a leading global city, with strengths in the arts, commerce, education, entertainment, fashion, finance, healthcare, media, professional services,
research and development, tourism, and transport all contributing to its prominence. It is one of the world's leading financial centres and has the fifth-or
sixth-largest metropolitan area GDP in the world depending on measurement.[note 3] London is a world cultural capital. It is the world's most-visited city as
measured by international arrivals and has the world's largest city airport system measured by passenger traffic. London is one of the world's leading
investment destinations, hosting more international retailers and ultra high-net-worth individuals than any other city. London's 43 universities form the
largest concentration of higher education institutes in Europe, and a 2014 report placed it first in the world university rankings. According to the report
London also ranks first in the world in software, multimedia development and design, and shares first position in technology readiness. In 2012, London became
the first city to host the modern Summer Olympic Games three times.
</item 55>

<item 56>
Public Health Agency of Canada
The Public Health Agency of Canada (French: Agence de la santé publique du Canada) is an agency of the Government of Canada that is responsible for public
health, emergency preparedness, and response and infectious and chronic disease control and prevention. It was formed by Order in Council in 2004 and
subsequently by legislation that came into force December 15, 2006 and it is member of the Federal Health Portfolio (along with Health Canada, the Canadian
Institute of Health Research, and other organizations).
</item 56>

<item 57>
World Food Programme
World Food Programme World Food Programme WFP Headquarters in Rome Abbreviation WFP, PAM Formation 1961 Type UN Humanitarian Programme Legal status Active
Headquarters Rome, Italy Head David Beasley Website www.wfp.org
</item 57>

<item 58>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 58>

<item 59>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 59>

<item 60>
Endangered Species Act of 1973
The question to be answered is whether a listed species will be harmed by the action and, if so, how the harm can be minimized. If harm cannot be avoided, the
project agency can seek an exemption from the Endangered Species Committee, an ad hoc panel composed of members from the executive branch and at least one
appointee from the state where the project is to occur. Five of the seven committee members must vote for the exemption to allow taking (to harass, harm,
pursue, hunt, shoot, wound, kill, trap, capture, or collect, or significant habitat modification, or to attempt to engage in any such conduct) of listed
species.
</item 60>

<item 61>
Portugal
Boars were found recently roaming at night inside large urban areas, like in Setubal. Protected areas of Portugal include one national park (Portuguese: Parque
Nacional), 12 natural parks (Portuguese: Parque Natural), nine natural reserves (Portuguese: Reserva Natural), five natural monuments (Portuguese: Monumento
Natural), and seven protected landscapes (Portuguese: Paisagem Protegida), which include the Parque Nacional da Peneda-Gerês, the Parque Natural da Serra da
Estrela and the Paul d'Arzila.
</item 61>

<item 62>
London
Transport is one of the four main areas of policy administered by the Mayor of London, however the mayor's financial control does not extend to the longer
distance rail network that enters London. In 2007 he assumed responsibility for some local lines, which now form the London Overground network, adding to the
existing responsibility for the London Underground, trams and buses. The public transport network is administered by Transport for London (TfL) and is one of
the most extensive in the world.
</item 62>

<item 63>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 63>

<item 64>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 64>

<item 65>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 65>

<item 66>
Anaphylaxis
In those in whom the cause is known and prompt treatment is available, the prognosis is good. Even if the cause is unknown, if appropriate preventative
medication is available, the prognosis is generally good. If death occurs, it is usually due to either respiratory (typically asphyxia) or cardiovascular causes
(shock), with 0.7–20% of cases causing death. There have been cases of death occurring within minutes. Outcomes in those with exercise-induced anaphylaxis are
typically good, with fewer and less severe episodes as people get older.
</item 66>

<item 67>
Gold reserve
9 2.6% 17 United Kingdom 310.3 7.2% 18 Lebanon 286.8 21.6% 19 Spain 281.6 17.5% 20 Kazakhstan 280.9 34.8%
</item 67>

<item 68>
Rivers of Fire and Ice
Rivers of Fire and Ice, or African Safari as it was alternately titled, is a Crown International Pictures 1969 motion picture filmed in documentary format.
Directed, written and produced by wildlife photographer Ron Shanin, the film is an account of a safari through "wildest" Africa and explores Africa's diversity
ranging from scorching deserts to the frozen heights of Mt. Kilimanjaro, and the life of the continent's inhabitants. The movie culminates with the eruption of
Mt Kilimanjaro.
</item 68>

<item 69>
Industrial and Labor Relations Review
Industrial and Labor Relations Review (ILR Review) is a publication of the Cornell University School of Industrial and Labor Relations. It is an
interdisciplinary journal publishing original research on all aspects of industrial relations. The editors are Rosemary Batt and Lawrence M. Kahn (Cornell
University). The target audience is composed of academics and practitioners in labor and employment relations.
</item 69>

<item 70>
Emergency Response Guidebook
The fourth section, with orange page borders, includes the actual response guides. Each of the 62 guides provides safety recommendations and directions on how
to proceed during the initial response phase (first thirty minutes) of the incident. It includes ``health ''and`` fire or explosion'' potential hazard
information (with the more dangerous hazard listed first). For example, ``the material gives off irritating vapors, easily ignited by heat, reactive with water
'';`` highly toxic, may be fatal if inhaled, swallowed or absorbed through skin''; etc.
</item 70>

<item 71>
Police
Colquhoun's utilitarian approach to the problem – using a cost-benefit argument to obtain support from businesses standing to benefit – allowed him to achieve
what Henry and John Fielding failed for their Bow Street detectives. Unlike the stipendiary system at Bow Street, the river police were full-time, salaried
officers prohibited from taking private fees. His other contribution was the concept of preventive policing; his police were to act as a highly visible
deterrent to crime by their permanent presence on the Thames. Colquhoun's innovations were a critical development leading up to Robert Peel's "new" police three
decades later.
</item 71>

<item 72>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 72>

<item 73>
Super Bowl
The NFL owners meet to make a selection on the site, usually three to five years prior to the event. In 2007, NFL commissioner Roger Goodell suggested that a
Super Bowl might be played in London, perhaps at Wembley Stadium. The game has never been played in a region that lacks an NFL franchise; seven Super Bowls have
been played in Los Angeles, but none were held there in the 21 - year period when the league had no team in the area. New Orleans, the site of the 2013 Super
Bowl, invested more than $1 billion in infrastructure improvements in the years leading up to the game.
</item 73>

<item 74>
Borat's Television Programme
Borat's Television Programme is a two-part compilation spin-off of "Da Ali G Show" by British television station Channel 4. The show features Borat Sagdiyev (,
) in the United States learning about the local culture and customs, much in the vein of the later movie "Borat: Cultural Learnings of America for Make Benefit
Glorious Nation of Kazakhstan". The two episodes contain Borat and Brüno segments from "Ali G in da USA", along with new and unseen interviews and shenanigans.
</item 74>

<item 75>
ISO 3166-2:BN
ISO 3166-2:BN is the entry for Brunei in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 75>

<item 76>
Hertfordshire Fire and Rescue Service
The Service Headquarters is located in Hertford whilst the Training and Development Centre and Fire Control Centre are located in Stevenage. It is administered
by a Fire Authority which is an internal part of Hertfordshire County Council. The Chief Fire Officer is Darryl Keen, assisted by Deputy Chief Fire Officer
Chris Bigland.
</item 76>

<item 77>
Clinical death
At the onset of clinical death, consciousness is lost within several seconds. Measurable brain activity stops within 20 to 40 seconds. Irregular gasping may
occur during this early time period, and is sometimes mistaken by rescuers as a sign that CPR is not necessary.  During clinical death, all tissues and organs
in the body steadily accumulate a type of injury called ischemic injury.
</item 77>

<item 78>
Wild Case Files
Wild Case Files is a documentary television series that premiered in the United Kingdom in July 2006 on the National Geographic Channel.
</item 78>

<item 79>
London
A number of world-leading education institutions are based in London. In the 2014/15 QS World University Rankings, Imperial College London is ranked joint 2nd
in the world (alongside The University of Cambridge), University College London (UCL) is ranked 5th, and King's College London (KCL) is ranked 16th. The London
School of Economics has been described as the world's leading social science institution for both teaching and research. The London Business School is
considered one of the world's leading business schools and in 2015 its MBA programme was ranked second best in the world by the Financial Times.
</item 79>

<item 80>
A Farewell to Arms
The novel is divided into five sections. In the first, Frederic Henry, an American paramedic serving in the Italian Army, is introduced to Catherine Barkley, an
English nurse, by his good friend and roommate, Rinaldi, a surgeon. Frederic attempts to seduce her; although he does n't want a serious relationship, his
feelings for Catherine build. Frederic is wounded in the knee by a mortar on the Italian Front and sent to a hospital in Milan, where Catherine is also sent.
</item 80>

<item 81>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 81>

<item 82>
Filet-O-Fish
As of December 2014, the Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 82>

<item 83>
Anti-aircraft warfare
However, the problem of deflection settings — 'aim-off' — required knowing the rate of change in the target's position. Both France and UK introduced
tachymetric devices to track targets and produce vertical and horizontal deflection angles. The French Brocq system was electrical, the operator entered the
target range and had displays at guns; it was used with their 75 mm. The British Wilson-Dalby gun director used a pair of trackers and mechanical tachymetry;
the operator entered the fuse length, and deflection angles were read from the instruments.
</item 83>

<item 84>
Employment Standards Act of British Columbia
The Employment Standards Act of British Columbia (Canada), is legislation enacted by the provincial government of British Columbia to protect the rights of
working people. Sections within the act outline the employers responsibility to their employees, notably things such as minimum wage, meal breaks, and parental
leave. The act also works to protect residents of the province by preventing employment discrimination.
</item 84>

<item 85>
Filet-O-Fish
As of December 2014, the US Filet - O - Fish contains a battered, fried fish fillet made from Alaska pollock. In the Republic of Ireland either hoki or Alaska
pollock may be served. In New Zealand and the United Kingdom Filet - O - Fish contains hoki instead of Alaska pollock. McDonald's Canada, United States, United
Kingdom, Australia, New Zealand, Portugal, Czech Republic, The Netherlands and Hong Kong use a half slice of cheese in each Filet - O - Fish sandwich.
</item 85>

<item 86>
Sound an Alarm
Sound an Alarm is a 1962 documentary about the role of the Royal Observer Corps during the event of a nuclear attack on the United Kingdom. It was also made in
1971.
</item 86>

<item 87>
Live in the UK 2008
Live in the UK 2008 is a live album by American rock band Paramore. The album is limited edition, with only a small number released featuring 3 live
performances in Manchester, Brixton and Birmingham. It is believed that only 1000 copies of this release were made. Originally, there was going to be an option
at each of the concerts to choose which live album could be bought. This was changed to only the Manchester live album being available at each of the dates.
Brixton and Birmingham live albums had to be bought by February 5.
</item 87>

<item 88>
New York City
The FDNY headquarters is located at 9 MetroTech Center in Downtown Brooklyn, and the FDNY Fire Academy is located on Randalls Island. There are three Bureau of
Fire Communications alarm offices which receive and dispatch alarms to appropriate units. One office, at 11 Metrotech Center in Brooklyn, houses
Manhattan/Citywide, Brooklyn, and Staten Island Fire Communications. The Bronx and Queens offices are in separate buildings.
</item 88>

<item 89>
The Man-Eater
The Man-Eater is a short adventure novel by American writer Edgar Rice Burroughs, written in May 1915, originally as a movie treatment. His working title for
the piece was Ben, King of Beasts. "The Man-Eater" is one of Burrough's rarer works. It was first published as a serial in the "New York Evening World"
newspaper under the present title from November 15–20, 1915, but did not appear in book form in Burroughs' lifetime. The first book edition was issued by Lloyd
Arthur Eshbach's "Fantasy Press" fanzine in 1955; it then appeared in the collection "Beyond Thirty and The Man-Eater", published by Science-Fiction & Fantasy
Publications in 1957. It was reprinted in paperback (without the hyphen in the title) as "The Man Eater: Ben, King of Beasts" by Fantasy House in 1974.
</item 89>

<item 90>
Bodyguard (British TV series)
Bodyguard Genre Drama Political thriller Created by Jed Mercurio Written by Jed Mercurio Directed by Thomas Vincent John Strickland Starring Richard Madden
Keeley Hawes Composer (s) Ruth Barrett Ruskin Williamson Country of origin United Kingdom Original language (s) English No. of series No. of episodes 6 (list of
episodes) Production Executive producer (s) Simon Heath Jed Mercurio Elizabeth Kilgarriff Producer (s) Priscilla Parish Eric Coulter Production location (s)
London, UK Cinematography John Lee Editor (s) Steve Singleton (ep 1 -- 3) Andrew John McClelland (ep 4 -- 6) Running time 56 -- 75 minutes Production company
(s) World Productions Distributor ITV Studios Global Entertainment Release Original network BBC One Picture format 1080i Audio format Stereo Original release 26
August 2018 (2018 - 08 - 26) -- present External links BBC Website Production website
</item 90>

<item 91>
Gregor von Helmersen
He was an author of numerous memoirs on the geology of Russia, especially on coal and other mineral deposits of the country; and he wrote also some explanations
to accompany separate sheets of the geological map of Russia.
</item 91>

<item 92>
Metrication in the United Kingdom
Adopting the metric system was discussed in Parliament as early as 1818 and some industries and even some government agencies had metricated, or were in the
process of metricating by the mid 1960s. A formal government policy to support metrication was agreed by 1965. This policy, initiated in response to requests
from industry, was to support voluntary metrication, with costs picked up where they fell. In 1969 the government created the Metrication Board as a quango to
promote and coordinate metrication. In 1978, after some carpet retailers reverted to pricing by the square yard rather than the square metre, government policy
shifted, and they started issuing orders making metrication mandatory in certain sectors. In 1980 government policy shifted again to prefer voluntary
metrication, and the Metrication Board was abolished. By the time the Metrication Board was wound up, all the economic sectors that fell within its remit except
road signage and parts of the retail trade sector had metricated.
</item 92>

<item 93>
Questioned document examination
The American Society for Testing and Materials, International (ASTM) publishes standards for many methods and procedures used by FDEs. E30. 02 was the ASTM
subcomittee for Questioned Documents. These guides were under the jurisdiction of ASTM Committee E30 on Forensic Sciences and the direct responsibility of
Subcommittee E30. 02 on Questioned Documents. The ASTM Questioned Document Section has been disbanded.
</item 93>

<item 94>
ISO 3166-2:BY
ISO 3166-2:BY is the entry for Belarus in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 94>

<item 95>
Embassy of the United Arab Emirates, London
The Embassy of the United Arab Emirates at 1-2 Grosvenor Crescent in the Grosvenor Crescent district of London, is the diplomatic mission of the United Arab
Emirates in the United Kingdom. The UAE also maintains a Consulate, Police Liaison Section & Cultural Attaché's office at 48 Prince's Gate, South Kensington, a
Military Attaché's Office at 6 Queen's Gate Terrace, South Kensington and a Health Section at 71 Harley Street, Marylebone.
</item 95>

<item 96>
1973 oil crisis
In response to American aid to Israel, on October 16, 1973, OPEC raised the posted price of oil by 70%, to $5.11 a barrel. The following day, oil ministers
agreed to the embargo, a cut in production by five percent from September's output and to continue to cut production in five percent monthly increments until
their economic and political objectives were met. On October 19, Nixon requested Congress to appropriate $2.2 billion in emergency aid to Israel, including $1.5
billion in outright grants. George Lenczowski notes, "Military supplies did not exhaust Nixon's eagerness to prevent Israel's collapse...This [$2.2 billion]
decision triggered a collective OPEC response." Libya immediately announced it would embargo oil shipments to the United States. Saudi Arabia and the other Arab
oil-producing states joined the embargo on October 20, 1973. At their Kuwait meeting, OAPEC proclaimed the embargo that curbed exports to various countries and
blocked all oil deliveries to the US as a "principal hostile country".
</item 96>

<item 97>
London broil
London broil is a beef dish made by broiling marinated beef, then cutting it across the grain into thin strips. Despite its name, the dish and the terminology
are North American, not British.
</item 97>

<item 98>
The Hitchhiker's Guide to the Galaxy
The Hitchhiker's Guide to the Galaxy (sometimes referred to as HG2G, HHGTTG or H2G2) is a comedy science fiction series created by Douglas Adams. Originally a
radio comedy broadcast on BBC Radio 4 in 1978, it was later adapted to other formats, including stage shows, novels, comic books, a 1981 TV series, a 1984
computer game, and 2005 feature film. A prominent series in British popular culture, The Hitchhiker's Guide to the Galaxy has become an international
multi-media phenomenon; the novels are the most widely distributed, having been translated into more than 30 languages by 2005.
</item 98>

<item 99>
Hunting
Unarmed fox hunting on horseback with hounds is the type of hunting most closely associated with the United Kingdom; in fact, "hunting" without qualification
implies fox hunting. What in other countries is called "hunting" is called "shooting" (birds) or "stalking" (deer) in Britain. Originally a form of vermin
control to protect livestock, fox hunting became a popular social activity for newly wealthy upper classes in Victorian times and a traditional rural activity
for riders and foot followers alike. Similar to fox hunting in many ways is the chasing of hares with hounds. Pairs of Sight hounds (or long-dogs), such as
greyhounds, may be used to pursue a hare in coursing, where the greyhounds are marked as to their skill in coursing the hare (but are not intended to actually
catch it), or the hare may be pursued with scent hounds such as beagles or harriers. Other sorts of foxhounds may also be used for hunting stags (deer) or mink.
Deer stalking with rifles is carried out on foot without hounds, using stealth.
</item 99>

<item 100>
77th Infantry Division (United Kingdom)
The 77th Infantry Division of the British Army was formed during the Second World War, from the re-organisation of the Devon and Cornwall County Division.
During its existence the division changed roles several times. On 20 December 1942, it became the 77th Infantry (Reserve) Division, training recruits in
infantry and armoured warfare. New recruits to the army were assigned to the 77th to complete their training.
</item 100>
=== END ITEM id=8399acc028e8438c ===
