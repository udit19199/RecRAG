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

=== ITEM id=a3d313b18e6c4806 ===
Gold sentences and facts:
Sentence 0: The Third Five - year Plan , stressed agriculture and improvement in the production of wheat , but the brief Sino - Indian War of 1962 exposed weaknesses in the economy and shifted the focus towards the defence industry and the Indian Army . In 1965 -- 1966 , India fought a War with Pakistan . There was also a severe drought in 1965 . The war led to inflation and the priority was shifted to price stabilisation . The construction of dams continued . Many cement and fertilizer plants were also built . Punjab began producing an abundance of wheat .
  Fact 0.0: The Third Five-year Plan stressed agriculture.
  Fact 0.1: The Third Five-year Plan stressed improvement in the production of wheat.
  Fact 0.2: The brief Sino-Indian War of 1962 exposed weaknesses in the economy.
  Fact 0.3: The brief Sino-Indian War of 1962 shifted the focus towards the defence industry and the Indian Army.
  Fact 0.4: India fought a war with Pakistan in 1965-1966.
  Fact 0.5: There was a severe drought in 1965.
  Fact 0.6: The war led to inflation.
  Fact 0.7: The priority was shifted to price stabilisation.
  Fact 0.8: The construction of dams continued.
  Fact 0.9: Many cement plants were built.
  Fact 0.10: Many fertilizer plants were built.
  Fact 0.11: Punjab began producing an abundance of wheat.

Retrieved items:
<item 1>
Five-Year Plans of India
The fleet had been deployed to warn India against attacking West Pakistan and extending the war . The target growth rate was 5.6 % , but the actual growth rate
was 3.3 % . Fifth Plan ( 1974 -- 1978 ) ( edit ) The Fifth Five - Year Plan laid stress on employment , poverty alleviation ( Garibi Hatao ) , and justice . The
plan also focused on self - reliance in agricultural production and defence . In 1978 the newly elected Morarji Desai government rejected the plan . The
Electricity Supply Act was amended in 1975 , which enabled the central government to enter into power generation and transmission . The Indian national highway
system was introduced and many roads were widened to accommodate the increasing traffic . Tourism also expanded . The twenty - point programme was launched in
1975 . It was followed from 1974 to 1979 . The Minimum Needs Programme ( MNP ) was introduced in the first year of the Fifth Five Year Plan ( 1974 -- 78 ) . The
objective of the programme is to provide certain basic minimum needs and thereby improve the living standards of the people .
</item 1>

<item 2>
Five-Year Plans of India
Contents ( hide ) 1 History 2 First Plan ( 1951 -- 1956 ) 3 Second Plan ( 1956 -- 1961 ) 4 Third Plan ( 1961 -- 1966 ) 5 Fourth Plan ( 1969 -- 1974 ) 6 Fifth
Plan ( 1974 -- 1978 ) 7 Rolling Plan ( 1978 -- 1980 ) 8 Sixth Plan ( 1980 -- 1985 ) 9 Seventh Plan ( 1985 -- 1990 ) 10 Annual Plans ( 1990 -- 1992 ) 11 Eighth
Plan ( 1992 -- 1997 ) 12 Ninth Plan ( 1997 -- 2002 ) 13 Tenth Plan ( 2002 -- 2007 ) 14 Eleventh Plan ( 2007 -- 2012 ) 15 Twelfth Plan ( 2012 -- 2017 ) 16 See
also 17 References 18 External links History ( edit ) Five - Year Plans ( FYPs ) are centralized and integrated national economic programs . Joseph Stalin
implemented the first Five Year Plan in the Soviet Union in the late 1920s .
</item 2>

<item 3>
Sino-Indian War
China 's first nuclear weapon test in October 1964 and its support of Pakistan in the 1965 India Pakistan War tended to confirm the American view of communist
world objectives , including Chinese influence over Pakistan . Lora Saalman opined in a study of Chinese military publications , that while the war led to much
blame , debates and ultimately acted as causation of military modernisation of India but the war is now treated as basic reportage of facts with relatively
diminished interest by Chinese analysts . India ( edit ) U.S. Ambassador to India John Kenneth Galbraith and Prime Minister Nehru conferring at the time of the
conflict . This photograph was taken by the United States Information Service ( USIS ) and sent to President John F. Kennedy with a letter from Galbraith dated
9 November 1962 . The aftermath of the war saw sweeping changes in the Indian military to prepare it for similar conflicts in the future , and placed pressure
on Indian prime minister Jawaharlal Nehru , who was seen as responsible for failing to anticipate the Chinese attack on India . Indians reacted with a surge in
patriotism and memorials were erected for many of the Indian troops who died in the war .
</item 3>

<item 4>
Sino-Indian War
64 ( 2 ) . Journal of International Affairs : 174 -- 175 . Jump up ^ `` ' Whoever has seen Aksai Chin , as I have , would want someone else to have it ' '' .
Indian Express . 3 March 2009 . Archived from the original on 7 March 2009 . Retrieved 25 June 2012 . Jump up ^ John Pike . `` Indo - Pakistan War of 1965 '' .
Globalsecurity.org . Archived from the original on 6 January 2017 . Retrieved 10 March 2017 . Jump up ^ 1971 India -- Pakistan War , Part VII : The Surrender ,
New Delhi : SAPRA Foundation , archived from the original on 2 January 2007 Jump up ^ `` 1971 War : ' I will give you 30 minutes ' '' . Sify.com . Archived from
the original on 24 June 2012 . Retrieved 25 June 2012 . Jump up ^ David Brewster .
</item 4>

<item 5>
Five-Year Plans of India
Hydroelectric power projects and five steel plants at Bhilai , Durgapur , and Rourkela were established with the help of Russia , Britain ( the U.K ) and West
Germany respectively . Coal production was increased . More railway lines were added in the north east . The Tata Institute of Fundamental Research and Atomic
Energy Commission of India was established as research institutes . In 1957 a talent search and scholarship program was begun to find talented young students to
train for work in nuclear power . The total amount allocated under the Second Five - Year Plan in India was Rs. 48 billion . This amount was allocated among
various sectors : power and irrigation , social services , communications and transport , and miscellaneous . `` The target growth rate was 4.5 % and the actual
growth rate was 4.27 % . '' Third Plan ( 1961 -- 1966 ) ( edit ) The Third Five - year Plan , stressed agriculture and improvement in the production of wheat ,
but the brief Sino - Indian War of 1962 exposed weaknesses in the economy and shifted the focus towards the defence industry and the Indian Army .
</item 5>

<item 6>
Sino-Indian War
China offered diplomatic support to Pakistan in this war but did not offer military support . In January 1966 , China condemned the Tashkent Agreement between
India and Pakistan as a Soviet - US plot in the region . In the Indo - Pakistani War of 1971 , Pakistan expected China to provide military support , but it was
left alone as India successfully helped the rebels in East Pakistan to found the new nation - state of Bangladesh . Involvement of other nations ( edit ) During
the conflict , Nehru wrote two desperate letters to U.S. President John F. Kennedy , requesting 12 squadrons of fighter jets and a modern radar system . These
jets were seen as necessary to beef up Indian air strength so that air - to - air combat could be initiated safely from the Indian perspective ( bombing troops
was seen as unwise for fear of Chinese retaliatory action ) . Nehru also asked that these aircraft be manned by American pilots until Indian airmen were trained
to replace them . These requests were rejected by the Kennedy Administration ( which was involved in the Cuban Missile Crisis during most of the Sino - Indian
War ) . The U.S.
</item 6>

<item 7>
Five-Year Plans of India
In 1965 -- 1966 , India fought a War with Pakistan . There was also a severe drought in 1965 . The war led to inflation and the priority was shifted to price
stabilisation . The construction of dams continued . Many cement and fertilizer plants were also built . Punjab began producing an abundance of wheat . Many
primary schools were started in rural areas . In an effort to bring democracy to the grass - root level , Panchayat elections were started and the states were
given more development responsibilities . State electricity boards and state secondary education boards were formed . States were made responsible for secondary
and higher education . State road transportation corporations were formed and local road building became a state responsibility . The target growth rate was 5.6
% , but the actual growth rate was 2.4 % . Due to miserable failure of the Third Plan the government was forced to declare `` plan holidays '' ( from 1966 -- 67
, 1967 -- 68 , and 1968 -- 69 ) . Three annual plans were drawn during this intervening period . During 1966 -- 67 there was again the problem of drought .
</item 7>

<item 8>
Sino-Indian War
The U.S. nonetheless provided non-combat assistance to Indian forces and planned to send the carrier USS Kitty Hawk to the Bay of Bengal to support India in
case of an air war . Some reports suggest a contradictory response from the U.S. According to former Indian diplomat G. Parthasarathy , `` only after we got
nothing from the US did arms supplies from the Soviet Union to India commence . '' In 1962 , President of Pakistan Ayub Khan made clear to India that Indian
troops could safely be transferred from the Pakistan frontier to the Himalayas . Aftermath ( edit ) China ( edit ) According to the China 's official military
history , the war achieved China 's policy objectives of securing borders in its western sector , as China retained de facto control of the Aksai Chin . After
the war , India abandoned the Forward Policy , and the de facto borders stabilised along the Line of Actual Control . According to James Calvin of Marine Corps
Command and Staff College , even though China won a military victory it lost in terms of its international image .
</item 8>

<item 9>
Sino-Indian War
The United States and the United Kingdom supported India 's response . However , the Soviet Union was preoccupied with the Cuban Missile Crisis and did not
offer the support it had provided in previous years . With the backing of other great powers , a 14 November letter by Nehru to Zhou once again rejected his
proposal . Neither side declared war , used their air force , or fully broke off diplomatic relations ; however , the conflict is commonly referred to as a war
. This war coincided with the Cuban Missile Crisis and was viewed by the western nations at the time as another act of aggression by the Communist bloc .
According to Calvin , the Chinese side evidently wanted a diplomatic resolution and discontinuation of the conflict . Continuation of war ( edit ) After Zhou
received Nehru 's letter ( rejecting Zhou 's proposal ) , the fighting resumed on the eastern theatre on 14 November ( Nehru 's birthday ) , with an Indian
attack on Walong , claimed by China , launched from the defensive position of Se La and inflicting heavy casualties on the Chinese . The Chinese resumed
military activity on Aksai Chin and NEFA hours after the Walong battle .
</item 9>

<item 10>
Five-Year Plans of India
The main advantage of the rolling plans is that they are flexible and are able to overcome the rigidity of fixed five year plans by mending targets , the object
of the exercise , projections and allocations as per the changing conditions in the country 's economy . The main disadvantage of this plan is that if the
targets are revised each year , it becomes very difficult to achieve them which are laid down in the five - year period and it turned out to be a complex plan .
Frequent revisions resulted in lack of stability in the economy which is essential for its balanced development and progress . Sixth Plan ( 1980 -- 1985 ) (
edit ) The Sixth Five - Year Plan marked the beginning of economic liberalisation . Price controls were eliminated and ration shops were closed . This led to an
increase in food prices and an increase in the cost of living . This was the end of Nehruvian socialism . The National Bank for Agriculture and Rural
Development was established for development of rural areas on 12 July 1982 by recommendation of the Shivaraman Committee . Family planning was also expanded in
order to prevent overpopulation .
</item 10>

<item 11>
Five-Year Plans of India
Indian Economy : Problems of development and planning . pune : Wishwa Prakashan . p. 676 . Jump up ^ `` National Development Council approves 12th Five Year
Plan '' . Indian Express . 2012 - 12 - 27 . Retrieved 2013 - 07 - 10 . Jump up ^ ( 1 ) External links ( edit ) Official website of the Planning Commission of
India India topics History Overviews Timeline Years Astronomy Economics Linguistics Maritime Mathematics Metallurgy Military Postal Science and technology
Pre-colonial Stone Age Indus Valley Civilization Vedic period Mahajanapadas Mauryas Middle kingdoms Hoysala Chola Pala Kakatiya Delhi Sultanate Vijayanagara
Mughals Marathas European trade Colonial Princely East India Company Plassey 1857 rebellion British Raj Railways Economy Army Zamindari Bengali renaissance
Political reforms Princely states Partition of Bengal Independence movement 1943 famine World War II Partition Republic Integration Non-Aligned Movement Five -
Year Plans Sino - Indian War Indo - Pakistani wars Green Revolution White Revolution Naxal Insurgency Smiling Buddha Space programme The Emergency Indian Peace
Keeping Force ( IPKF ) Economic
</item 11>

<item 12>
Five-Year Plans of India
Family planning was also expanded in order to prevent overpopulation . In contrast to China 's strict and binding one - child policy , Indian policy did not
rely on the threat of force . More prosperous areas of India adopted family planning more rapidly than less prosperous areas , which continued to have a high
birth rate . The Sixth Five - Year Plan was a great success to the Indian economy . The target growth rate was 5.2 % and the actual growth rate was 5.7 % . The
only Five - Year Plan which was done twice . Seventh Plan ( 1985 -- 1990 ) ( edit ) The Seventh Five - Year Plan was led by the Congress Party with Rajiv Gandhi
as the prime minister . The plan laid stress on improving the productivity level of industries by upgrading of technology . The main objectives of the Seventh
Five - Year Plan were to establish growth in areas of increasing economic productivity , production of food grains , and generating employment through `` Social
Justice '' .
</item 12>

<item 13>
Five-Year Plans of India
During 1966 -- 67 there was again the problem of drought . Equal priority was given to agriculture , its allied activities , and industrial sector . The
government of India declared `` Devaluation of Rupee '' to increase the exports of the country . The main reasons for plan holidays were the war , lack of
resources , and increase in inflation after that plan holiday was created . Fourth Plan ( 1969 -- 1974 ) ( edit ) At this time Indira Gandhi was the Prime
Minister . The Indira Gandhi government nationalised 14 major Indian banks and the Green Revolution in India advanced agriculture . In addition , the situation
in East Pakistan ( now Bangladesh ) was becoming dire as the Indo - Pakistan War of 1971 and Bangladesh Liberation War took funds earmarked for industrial
development . India also performed the Smiling Buddha underground nuclear test ( Pokhran - 1 ) in Rajasthan on May 18 , 1974 , partially in response to the
United States deployment of the Seventh Fleet in the Bay of Bengal . The fleet had been deployed to warn India against attacking West Pakistan and extending the
war .
</item 13>

<item 14>
Sino-Indian War
However , Indian patrols south of the McMahon line were expelled and suffered casualties in the Chinese attack . Zhou also told Nixon that Chairman Mao ordered
the troops to return to show good faith . The Indian government maintains that the Chinese military could not advance further south due to logistical problems
and the cut - off of resource supplies . While Western nations did not view Chinese actions favourably because of fear of the Chinese and competitiveness ,
Pakistan , which had had a turbulent relationship with India ever since the Indian partition , improved its relations with China after the war . Prior to the
war , Pakistan also shared a disputed boundary with China , and had proposed to India that the two countries adopt a common defence against `` northern ''
enemies ( i.e. China ) , which was rejected by India . However , China and Pakistan took steps to peacefully negotiate their shared boundaries , beginning on 13
October 1962 , and concluding in December of that year . Pakistan also expressed fear that the huge amounts of western military aid directed to India would
allow it to threaten Pakistan 's security in future conflicts .
</item 14>

<item 15>
Sino-Indian War
Additionally , China 's military aid to Pakistan as well is a matter of concern to the Indian public , as the two sides have engaged in various wars . On 6 July
2006 , the historic Silk Road passing through this territory via the Nathu La pass was reopened . Both sides have agreed to resolve the issues by peaceful means
. In October 2011 , it was stated that India and China will formulate a border mechanism to handle different perceptions as to the LAC and resume the bilateral
army exercises between Indian and Chinese army from early 2012 . In popular culture ( edit ) Vidyadhar Shastri wrote a Sanskrit poem Himadri Mahtyam to exhort
Indians to defend the Himalaya Australian author Jon Cleary wrote a novel set at the time of the conflict , The Pulse of Danger ( 1966 ) . A Hindi movie ,
Haqeeqat ( 1964 ) , and a Tamil movie , Ratha Thilagam ( 1963 ) , were based on events of the Sino - Indian war .
</item 15>

<item 16>
Five-Year Plans of India
The University Grants Commission ( UGC ) was set up to take care of funding and take measures to strengthen the higher education in the country . Contracts were
signed to start five steel plants , which came into existence in the middle of the Second Five - Year Plan . The plan was quasi successful for the government .
Second Plan ( 1956 -- 1961 ) ( edit ) The Second Plan was particularly in the development of the public sector and `` rapid Industrialisation '' . The plan
followed the Mahalanobis model , an economic development model developed by the Indian statistician Prasanta Chandra Mahalanobis in 1953 . The plan attempted to
determine the optimal allocation of investment between productive sectors in order to maximise long - run economic growth . It used the prevalent state of art
techniques of operations research and optimization as well as the novel applications of statistical models developed at the Indian Statistical Institute . The
plan assumed a closed economy in which the main trading activity would be centred on importing capital goods .
</item 16>

<item 17>
Sino-Indian War
The CIA later revealed that at that time the Chinese had neither the fuel nor runways long enough for using their air force effectively in Tibet . Indians in
general became highly sceptical of China and its military . Many Indians view the war as a betrayal of India 's attempts at establishing a long - standing peace
with China and started to question the once popular `` Hindi - Chini bhai - bhai '' ( meaning `` Indians and Chinese are brothers '' ) . The war also put an end
to Nehru 's earlier hopes that India and China would form a strong Asian Axis to counteract the increasing influence of the Cold War bloc superpowers . The
unpreparedness of the army was blamed on Defence Minister Menon , who resigned his government post to allow for someone who might modernise India 's military
further . India 's policy of weaponisation via indigenous sources and self - sufficiency was thus cemented . Sensing a weakened army , Pakistan , a close ally
of China , began a policy of provocation against India by infiltrating Jammu and Kashmir and ultimately triggering the Second Kashmir War with India in 1965 and
Indo - Pakistani war of 1971 .
</item 17>

<item 18>
Sino-Indian War
According to Patterson , the Indian motives were threefold : Test Chinese resolve and intentions regarding India . Test whether India would enjoy Soviet backing
in the event of a Sino - Indian war . Create sympathy for India within the U.S. , with whom relations had deteriorated after the Indian annexation of Goa . On
10 July 1962 , 350 Chinese troops surrounded an Indian post in Chushul ( north of the McMahon Line ) but withdrew after a heated argument via loudspeaker . On
22 July , the Forward Policy was extended to allow Indian troops to push back Chinese troops already established in disputed territory . Whereas Indian troops
were previously ordered to fire only in self - defence , all post commanders were now given discretion to open fire upon Chinese forces if threatened . In
August , the Chinese military improved its combat readiness along the McMahon Line and began stockpiling ammunition , weapons and gasoline . Given his
foreknowledge of the coming Cuban Missile Crisis , Mao Zedong was able to persuade Nikita Khrushchev to reverse the Russian policy of backing India , at least
temporarily . In mid-October , the Communist organ Pravda encouraged peace between India and China .
</item 18>

<item 19>
Five-Year Plans of India
The most important feature of this phase was active role of state in all economic sectors . Such a role was justified at that time because immediately after
independence , India was facing basic problems -- deficiency of capital and low capacity to save . The target growth rate was 2.1 % annual gross domestic
product ( GDP ) growth ; the achieved growth rate was 3.6 % the net domestic product went up by 15 % . The monsoon was good and there were relatively high crop
yields , boosting exchange reserves and the per capita income , which increased by 8 % . National income increased more than the per capita income due to rapid
population growth . Many irrigation projects were initiated during this period , including the Bhakra , Hirakud , Mettur Dam and Damodar Valley dams . The World
Health Organization ( WHO ) , with the Indian government , addressed children 's health and reduced infant mortality , indirectly contributing to population
growth . At the end of the plan period in 1956 , five Indian Institutes of Technology ( IITs ) were started as major technical institutions .
</item 19>

<item 20>
Five-Year Plans of India
The target growth rate was 4.4 % and the actual growth rate was 4.8 % . Rolling Plan ( 1978 -- 1980 ) ( edit ) The Janata Party government rejected the Fifth
Five - Year Plan and introduced a new Sixth Five - Year Plan ( 1978 -- 1980 ) . This plan was again rejected by the Indian National Congress government in 1980
and a new Sixth Plan was made. The Rolling Plan consists of three kind of plans that were proposed . The First Plan is for the present year which comprises the
annual budget and Second is a plan for a fixed number of years , which may be 3 , 4 or 5 years . Plan number two is kept changing as per the requirements of the
Indian economy . The Third Plan is a perspective plan which is for long terms i.e. for 10 , 15 or 20 years . Hence there is no fixation of dates in for the
commencement and termination of the plan in the rolling plans .
</item 20>
=== END ITEM id=a3d313b18e6c4806 ===

=== ITEM id=d638d173dc1c1319 ===
Gold sentences and facts:
Sentence 0:  Cacareco's candidacy inspired the Rhinoceros Party of Canada, nominally led by the rhinoceros Cornelius the First.
  Fact 0.0: Cacareco's candidacy inspired the Rhinoceros Party of Canada.
  Fact 0.1: The Rhinoceros Party of Canada was nominally led by the rhinoceros Cornelius the First.
Sentence 1: The Rhinoceros Party (French: "Parti Rhinocéros") was a registered political party in Canada from the 1960s to the 1990s.
  Fact 1.0: The Rhinoceros Party's French name is 'Parti Rhinoceros'.
  Fact 1.1: The Rhinoceros Party was a registered political party in Canada.
  Fact 1.2: The Rhinoceros Party was a registered political party in Canada from the 1960s to the 1990s.

Retrieved items:
<item 1>
LPRadicals, founded in 2006, opposed Libertarian platform deletions and promotes four strategic principles; active at conventions through 2016. Hong Kong’s CHRF
unites pan-democratic groups and organizes July 1 marches. The U.S. Republican Party arose in 1854 opposing the Kansas–Nebraska Act. Preston Manning’s 1992 book
traces his life and Reform Party’s rise and later merger into today’s Conservatives. Canada’s Aboriginal Peoples Party (2005)
</item 1>

<item 2>
Montreal Victorias
The Victoria Hockey Club of Montreal, Quebec, Canada was an early men's amateur ice hockey club.

 Its date of origin is ascribed to either 1874, 1877 or 1881, making it either the first or second organized ice hockey club after McGill University.

 The club played at its own rink, the Victoria Skating Rink in Montreal.

 The club was winners of the Stanley Cup in 1895 and held it except for a period in 1896 until 1899.

 The club remained amateur, splitting from the ranks of teams turned professional in 1908.

 The amateur hockey club was the first winner of the Allan Cup and continued in play until 1939 after its 65th season.

 The club often also fielded junior and intermediate teams.
</item 2>

<item 3>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 3>

<item 4>
Cabécar language
The Cabécar language is an indigenous American language of the Chibchan language family which is spoken by the Cabécar people in Costa Rica.

 Specifically, it is spoken in the inland Turrialba Region of the Cartago Province.

 80% of speakers are monolingual; as of 2007, it is the only indigenous language in Costa Rica with monolingual adults.

 The language is also known by its dialect names Chirripó, Estrella, Telire, and Ujarrás.
</item 4>

<item 5>
La Belle Province (restaurant)
La Belle Province (English: The Beautiful Province ) is a well-known fast food restaurant chain in the province of Quebec, Canada.

 It is also known as "LBP", "LB", "BP", "La Belle Pro", "Belle Pro", "La Belle" or "Labelle", as nicknames.

 Each location is independently franchised; some are open 24 hours a day.
</item 5>

<item 6>
Rhinoceros Party of Canada (1963–93)
The Rhinoceros Party (French: "Parti Rhinocéros") was a registered political party in Canada from the 1960s to the 1990s.

 Operating within the tradition of political satire, the Rhinoceros Party's basic credo, their so-called primal promise, was "a promise to keep none of our
promises".

 They then promised outlandishly impossible schemes designed to amuse and entertain the voting public.
</item 6>

<item 7>
Aboriginal Peoples Party of Canada
The Aboriginal Peoples Party of Canada (APP) is a Canadian political party that was founded in 2005.

 The party was conceived by University of Lethbridge student Myron Wolf Child.

 It held its founding meeting on August 21, 2005, in St. Albert, Alberta.

 The APP was headed by interim leader Bill Montour, a former Chief of the Six Nations Reserve in Ontario.

 In October 2005, the party had 122 confirmed members, just less than half the number needed to register as an official party in Canada.

 In late October 2005, the APP sought to unite with the First Peoples National Party of Canada which also had fewer than the number of confirmed members needed
to become a registered political party.

 The First Peoples National Party of Canada became an eligible political party on December 6, 2005.

 Whether or not this was accomplished through a merger with the APP is unclear.

 If this is the case, the APP no longer exists, but, as one of the stipulations of a possible merger was that a name for the new party would be determined at
the party's first convention, it is possible that the name Aboriginal Peoples Party of Canada will come into usage again.
</item 7>

<item 8>
Pizza 73
Pizza 73 is a Canadian restaurant chain that offers a number of different styles of pizza, along with chicken wings.

 It has been operated by Pizza Pizza since 2007.

 Toronto-based Pizza Pizza had acquired the restaurant for a total of $CAN70.2 million.

 There are 89 locations throughout Western Canada, which include the provinces of British Columbia, Alberta, and Saskatchewan.

 The restaurant's name originates from its original phone number: 473–7373.

 Founded by David Tougas and Guy Goodwin in 1985, Pizza 73 is headquartered in Edmonton, Alberta, Canada.
</item 8>

<item 9>
Comedy in the Golden Age of Mexican cinema
Film became popular and well known in Mexico during “El Porfiriato” which represents the reign of Porfirio Díaz as dictator in Mexico.

 On August 6, 1896 the first films began to be released and were called/known as “Vistas”.

 In other words, views.

 At the time, the Catholic Church and the press were strongly opposed to the “vistas” because of the violence and women that was portrayed.

 They protested against them.

 Another important aspect was the projection of the Mexican Revolution to the public through film.

 It was a way for many to understand what was happening politically.

 Many agree that rather than the Mexican Revolution being a repression for the film industry, it was more of a motivator in the way it portrayed every battle
and struggle.

 With the positive energy that the Mexico’s film industries was receiving, it began to evolve into “El Cine Sonoro” which translates to the cinema of sound.

 This was the era in which sound was being added into the silent films.

 Sadly, it was not as successful as many directors and film maker though it would be.
</item 9>

<item 10>
Canada grew from British North American colonies into a federation in 1867; Newfoundland and Labrador joined in 1949. The Statute of Westminster (1931) granted
legislative sovereignty, completed by the Canada Act (1982). The Stamp Act taxed colonial printed materials, prompting the 1765 Stamp Act Congress. The West
Indies Federation (1958–62) collapsed amid political disputes. Other topics include the Royal Mint, archaeological hoards, Canadian file sharing, Wood Green’s
war memorial, Québec
</item 10>

<item 11>
Cacareco
Cacareco (1954-1962) was a female black rhinoceros exhibited in Brazilian zoos.

 She became famous as a candidate for the 1958 São Paulo city council elections with the intention of protesting against political corruption.

 Electoral officials did not accept Cacareco's candidacy, but she eventually won 100,000 votes, more than any other party in that same election (which was also
marked by rampant absenteeism).

 Today, the term "voto Cacareco" (Cacareco vote) is commonly used to describe protest votes in Brazil.

 Cacareco's candidacy inspired the Rhinoceros Party of Canada, nominally led by the rhinoceros Cornelius the First.
</item 11>

<item 12>
Revolutionary Communist Party of Canada
The Revolutionary Communist Party of Canada, or RCP Canada, is a revolutionary communist party oriented around Marxism-Leninism-Maoism.

 The creation of the organizational stage of the Party was adopted at what was called the "Revolutionary Communist Conference", which was held in Montreal,
Quebec in November 2000 by activists and former members of the labour union movements and youth organizations of the 1960s, 1970s and 1980s, who felt that the
revolutionary situation in Canada warranted the creation of a Party dedicated to a communist revolution.

 The party was initially called the Revolutionary Communist Party (Organizing Committees) (RCP(OC)).

 At this conference, participants adopted the Party's first Draft Programme.

 Because of the location of the conference, the majority of the founding members were French-speaking Quebecers, and the Party began an extensive effort to
reach out to the rest of Canada, starting with the Canadian Revolutionary Congress held in November 2006 in Toronto.

 It is not recognized as a political party by Elections Canada, because the party rejects what it calls the "bourgeois electoral system" and doesn't seek
recognition by the State.
</item 12>

<item 13>
Canadian National Exhibition Association Act
Canadian National Exhibition Association Act is a provincial statute first passed in 1983 and amended in 1999 to establish the governance and operation of the
Canadian National Exhibition.
</item 13>

<item 14>
Western Canada Miners
The Western Canada Miners (also known as just the Canada Miners) are a professional independent baseball team based in Yuma, Arizona, and representing western
Canada.

 They play in the developmental Arizona Winter League, a short-season instructional winter league affiliated with the North American League and they play their
home games at Desert Sun Stadium in Yuma, as well as the San Diego Surf Dawgs, Saskatchewan Silver Sox, Team Canada and Yuma Scorpions.

 The team uses the logo and uniforms of the now-defunct Mesa Miners team and are owned by Diamond Sports & Entertainment.
</item 14>

<item 15>
The Famines (band)
The Famines are a Canadian indie rock band formed in 2008 in Edmonton, Alberta, Canada now based in Montreal, Quebec, Canada.

 The two piece band uses a modern and minimalistic approach that draws comparison to mid 1970's protopunk and fuzzy garage rock.

The band name is meant to be a commentary on the continued feeling of emptiness and lacking in a society that is materially fulfilled.

 The band has two members, R. E. Biesinger on guitar and vocals, and Drew Demers on the drums.
</item 15>

<item 16>
The New Canada
The New Canada is a Canadian political literature book written by Reform Party of Canada founder and leader Preston Manning and published by Macmillan Canada.

 The book explains the personal, religious, and political life of Preston Manning and explains the roots and beliefs of the Reform Party.

 At the time of its publishing in 1992, Reform had become a popular populist conservative party in Western Canada after the mainstream Progressive Conservative
Party of Canada was collapsing in support and in 1991 decided to expand eastward into Ontario and the Maritimes.

 One year later the PC party collapsed in the 1993 federal election, allowing the Reform Party to make political history in Canada, deplacing the PCs as the
dominant conservative party in Canada.

 Reform, later renamed the Canadian Alliance, merged with the PC Party in 2003, to form a united right-wing alternative to the governing Liberal Party of
Canada, named the Conservative Party of Canada which has dropped many of the populist themes that the Reform Party had.
</item 16>

<item 17>
Politics of Canada
The politics of Canada function within a framework of parliamentary democracy and a federal system of parliamentary government with strong democratic
traditions.

 Canada is a constitutional monarchy, in which the Monarch is head of state.

 The country has a multi-party system in which many of its legislative practices derive from the unwritten conventions of and precedents set by the United
Kingdom's Westminster Parliament.

 However, Canada has evolved variations: party discipline in Canada is stronger than in the United Kingdom and more parliamentary votes are considered motions
of confidence, which tends to diminish the role of non-Cabinet Members of Parliament, (MPs).

 Such members, in the government caucus, and junior or lower-profile members of opposition caucuses, are known as backbenchers. Backbenchers can, however, exert
their influence by sitting in parliamentary committees, like the Public Accounts Committee or the National-Defence Committee.
</item 17>

<item 18>
National Advancement Party of Canada
The National Advancement Party of Canada (French: "Parti de l'Essor National du Canada" ) is a minor federal political party in Canada.

 The party describes itself as for "advancement of the Canadian people and Canada".

 The party was formed in 2014 and registered with Elections Canada in 2015, initially under the name Democratic Advancement Party of Canada.

 The party is headquartered in Calgary, Alberta and led by writer Stephen Garvey.
</item 18>

<item 19>
2015 Pan American Games
The 2015 Pan American Games, officially the XVII Pan American Games and commonly known as the Toronto 2015 Pan-Am Games (French: "Jeux panaméricains de 2015 à
Toronto" ), were a major international multi-sport event celebrated in the tradition of the Pan American Games, as governed by Pan American Sports Organization
(PASO).

 The games were held from July 10 to 26, 2015 in Toronto, Ontario, Canada; preliminary rounds in certain events began on July 7, 2015.

 These were the third Pan American games hosted by Canada, and the first in the province of Ontario.

 The Games were held at venues in Toronto and seventeen other Golden Horseshoe communities.

 The Pan American Games and 2015 Parapan American Games were organized by the Toronto Organizing Committee for the 2015 Pan and Parapan American Games (TO2015).
</item 19>

<item 20>
Mabel May
Henrietta Mabel May (September 11, 1877 – October 8, 1971), was a Canadian artist in the early 20th century and an organizer of women artists.

 Based in Quebec early in her career, and later in her life, Vancouver, she was a well-known painter and member of multiple important Canadian artist groups,
including the Art Association of Montreal, the Beaver Hall Group and the Canadian Group of Painters.

 Her works have been displayed at the Canadian War Memorial, National Gallery, the Vancouver Art Gallery and many smaller galleries throughout Quebec.

 She has been commonly referred to as the “Emily Carr of Montreal” due to her interest in landscape and nature focused artwork.

 Her artwork was mostly influenced by her avid interest in French Impressionists.
</item 20>
=== END ITEM id=d638d173dc1c1319 ===

=== ITEM id=3d2ad654f000ab2c ===
Gold sentences and facts:
Sentence 0: It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which often involves group A red cells being given to a patient with group O type blood . Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
  Fact 0.0: The condition is also known as an immediate hemolytic transfusion reaction
  Fact 0.1: The reaction is a medical emergency
  Fact 0.2: The reaction results from rapid destruction of the donor red blood cells by host antibodies
  Fact 0.3: The host antibodies involved are IgG and IgM
  Fact 0.4: The reaction is usually related to ABO blood group incompatibility
  Fact 0.5: The most severe ABO incompatibility often involves group A red cells being given to a patient with group O type blood
  Fact 0.6: Properdin binds to complement C3 in the donor blood
  Fact 0.7: Properdin's binding facilitates the reaction through the alternate pathway cascade
  Fact 0.8: The donor cells become coated with IgG
  Fact 0.9: The IgG-coated donor cells are subsequently removed by macrophages in the reticuloendothelial system (RES)
  Fact 0.10: Jaundice may also occur
  Fact 0.11: Disseminated intravascular coagulation (DIC) may also occur
  Fact 0.12: The most common cause of the reaction is clerical error
  Fact 0.13: Clerical error means the wrong unit of blood being given to the patient

Retrieved items:
<item 1>
Retina
Recombinant adeno - associated virus ( rAAV ) vectors possess a number of features that render them ideally suited for retinal gene therapy , including a lack
of pathogenicity , minimal immunogenicity , and the ability to transduce postmitotic cells in a stable and efficient manner . rAAV vectors are increasingly
utilized for their ability to mediate efficient transduction of retinal pigment epithelium ( RPE ) , photoreceptor cells and retinal ganglion cells . Each cell
type can be specifically targeted by choosing the appropriate combination of AAV serotype , promoter , and intraocular injection site . Several clinical trials
have already reported positive results using rAAV to treat Leber 's congenital amaurosis , showing that the therapy was both safe and effective . There were no
serious adverse events , and patients in all three studies showed improvement in their visual function as measured by a number of methods . The methods used
varied among the three trials , but included both functional methods such as visual acuity and functional mobility as well as objective measures that are less
susceptible to bias , such as the pupil 's ability to respond to light and improvements on functional MRI .
</item 1>

<item 2>
Iron supports the formation of new blood cells in bone marrow. The spleen is classified as part of the lymphatic system, though its full range of functions is
not understood. The liver, the body’s second-largest organ after the skin, is an accessory digestive gland central to metabolism. It detoxifies substances,
makes proteins and digestive biochemicals, stores glycogen, produces glucose, and supports carbohydrate and protein metabolism. It also synthesizes cholesterol,
fats, and most lipoproteins.
</item 2>

<item 3>
Acute hemolytic transfusion reaction
ISBN 1 - 4051 - 3649 - 9 . Jump up ^ Molthan L , Matulewicz TJ , Bansal - Carver B , Benz EJ ( 1984 ) . `` An immediate hemolytic transfusion reaction due to
anti-C and a delayed hemolytic transfusion reaction due to anti-Ce + e : hemoglobinemia , hemoglobinuria and transient impaired renal function '' . Vox Sang. 47
( 5 ) : 348 -- 53 . doi : 10.1111 / j. 1423 - 0410.1984. tb04138. x . PMID 6438912 . Jump up ^ `` The 2011 National Blood Collection and Utilization Survey
Report '' ( PDF ) . Department of Health and Human Services . Retrieved 21 January 2016 . Jump up ^ Bolton - Maggs , PHB ; Poles , D ; et al . ( The Serious
Hazards of Transfusion ( SHOT ) Steering Group ) ( 2015 ) . The 2014 Annual SHOT Report ( 2015 ) ( PDF ) .
</item 3>

<item 4>
Acute hemolytic transfusion reaction
Acute hemolytic transfusion reaction - wikipedia Acute hemolytic transfusion reaction Jump to : navigation , search This article may be too technical for most
readers to understand . Please help improve it to make it understandable to non-experts , without removing the technical details . ( January 2018 ) ( Learn how
and when to remove this template message ) An acute hemolytic transfusion reaction ( AHTR ) is a type of transfusion reaction that is associated with hemolysis
. It occurs very soon after the transfusion , and within 24 hrs post-transfusion . It can occur quickly upon transfusing a few milliliters , or up to 1 -- 2
hours post-transfusion . It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid
destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which
often involves group A red cells being given to a patient with group O type blood .
</item 4>

<item 5>
Acute hemolytic transfusion reaction
( hide ) Complications of surgical and medical care ( T80 -- T88 , 996 -- 999 ) Transfusion reactions Transfusion hemosiderosis TRALI TACO TA - GvHD FNHTR Acute
/ Delayed hemolytic transfusion reaction Vaccine injury Eczema vaccinatum Other Serum sickness Malignant hyperthermia Herxheimer reaction Graft - versus - host
disease Retrieved from `` https://en.wikipedia.org/w/index.php?title=Acute_hemolytic_transfusion_reaction&oldid=821817747 '' Categories : Transfusion reactions
Complications of surgical and medical care Transfusion medicine Hidden categories : Wikipedia articles that are too technical from January 2018 All articles
that are too technical Articles needing expert attention from January 2018 All articles needing expert attention Talk Contents About Wikipedia Add links This
page was last edited on 22 January 2018 , at 20 : 29 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc.
</item 5>

<item 6>
Acute hemolytic transfusion reaction
It may also be caused by other non-ABO IgG antibodies such as Rh , Kell , or Duffy . The former results in a severe intravascular hemolysis and the latter
typically causes extravascular hemolysis . The reactions are mediated by cytokines like TNF , IL - 8 , monocyte chemoattractant protein , IL - 1 etc .
Non-immune mediated ( edit ) These occur when RBCs are damaged before transfusion , resulting in hemoglobinemia and hemoglobinuria . Clinical symptoms are nil
or milder . Diagnosis ( edit ) Differential diagnoses ( edit ) Disseminated intravascular coagulation Hemolytic anemia Pulmonary edema Septic shock Management (
edit ) In case of antibody - mediated acute hemolytic transfusion reactions , Immediately discontinue the transfusion while maintaining venous access for
emergency management . Anticipate low blood pressure , kidney failure , and DIC . Prophylactic measures to reduce the risk of renal failure may include low -
dose dopamine , vigorous hydration with intravenous crystalloid solutions ( e.g.
</item 6>

<item 7>
Acute hemolytic transfusion reaction
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Acute hemolytic transfusion reaction (AHTR) is a medical emergency occurring during or within 24 hours of transfusion, often after a clerical error causes
ABO-incompatible blood to be given. Recipient antibodies destroy donor red cells: complement-mediated intravascular hemolysis can cause hemoglobinuria, shock,
DIC, jaundice and kidney failure; IgG-mediated extravascular destruction is usually milder. Signs include fever, hypotension and red urine; testing may
</item 8>

<item 9>
Acute hemolytic transfusion reaction
The 2014 Annual SHOT Report ( 2015 ) ( PDF ) . SHOT . ISBN 978 - 0 - 9558648 - 7 - 2 . ^ Jump up to : Laura , Dean ( 2005 ) . Blood Groups and Red Cell Antigens
. Bethesda , United States : National Center for Biotechnology Information . Retrieved 4 October 2017 . Jump up ^ Harrison 's Principles of Internal Medicine (
18th ed . ) . p. 954 . Jump up ^ `` Transfusion Reactions '' . Retrieved 19 November 2012 . Jump up ^ `` Complications of Transfusion : Transfusion Medicine :
Merck Manual Professional '' .
</item 9>

<item 10>
Blood type distribution by country
Retrieved 2010 - 11 - 19 . Jump up ^ Tipos Sanguíneos Archived 9 March 2013 at the Wayback Machine . Jump up ^ Canadian Blood Services - Société canadienne du
sang . `` Types & Rh System , Canadian Blood Services '' . Retrieved 2010 - 11 - 19 . Jump up ^ - ΚENTΡΟ ΑΙΜΑΤΟΣ Jump up ^ Czech Red Cross . `` Podíl krevních
skupin v populaci České republiky '' . Archived from the original on 24 June 2009 . Retrieved 2011 - 03 - 18 . Jump up ^ Frequency of major blood groups in the
Danish population . Jump up ^ `` ¿ Por qué donar Sangre ? ¡ Para Salvar Vidas ! '' ( Why donate blood ? to save lives ! ) . Cruz Roja Salvadoreña ( in Spanish )
. Retrieved 2017 - 11 - 23 .
</item 10>

<item 11>
Blood type distribution by country
Jump up ^ `` Blood Type Frequencies by Country including the Rh Factor '' . Jump up ^ `` Irish Blood Transfusion Service - Irish Blood Group Type Frequency
Distribution '' . Irish Blood Transfusion Service . Retrieved 2009 - 11 - 07 . Jump up ^ `` The national rescue service in Israel '' ( in Hebrew ) . Mdais.org .
Archived from the original on 26 November 2010 . Retrieved 2010 - 11 - 19 . Jump up ^ `` Blood Types in Jamaica '' . National Blood Transfusion Service .
Retrieved 2017 - 11 - 23 . Jump up ^ `` 血液 の 知識 '' . Japanese Red Cross Society . Archived from the original on 2012 - 07 - 29 . Retrieved 2012 - 08 - 07 . Jump
up ^ `` Croix Rouge '' . Retrieved 2017 - 01 - 21 . Jump up ^ `` Voorraad Erytrocytenconcentraten Bij Sanquin '' ( in Dutch ) .
</item 11>

<item 12>
Acute hemolytic transfusion reaction
Types ( edit ) Acute hemolytic transfusion reactions are divided into two types . Intravascular haemolysis ( edit ) The most common cause of this reaction is
ABO blood groups incompatibility , secondary to human errors . In this process , the donor 's red blood cells are destroyed by recipient 's preformed antibodies
through the activation of complement system . Thus , the donor 's red blood cells break open and releases haemoglobin into the blood . The haemoglobin is then
excreted into urine , causes haemoglobinuria . Meanwhile , haemoglobin can also pass through the liver system and process into bilirubin , which accumulates
under the skin , causing jaundice . The release of red blood cell debris and the activation of complement system causes uncontrolled clotting ( disseminated
intravascular coagulation ) and circulatory shock . Extravascular haemolysis ( edit ) In this case , the donor 's red blood cells are recognised and bound to
IgG antibodies .
</item 12>

<item 13>
The excerpt briefly describes acute hemolytic transfusion reaction: usually ABO incompatibility triggers red-cell destruction, potentially causing fever,
hypotension, hemoglobinuria, shock, DIC, jaundice, and kidney failure. Most of the text compiles retinal-science topics and references: anatomy, neural
pathways, OCT, vascular patterns and cardiovascular risk, disease diagnosis, gene therapy (especially AAV/RPE65 for LCA), neuroprotection, transplantation,
artificial retinas,
</item 13>

<item 14>
Acute hemolytic transfusion reaction
About 20 deaths occur annually in the US due to AHTR . Epidemiology ( edit ) Acute hemolytic , immune mediated ( fatal ) - 1 per 250,000 - 600,000 Acute
hemolytic , immune mediated ( nonfatal ) - 1 per 6000 - 33,000 Acute hemolytic , nonimmune - Infrequent References ( edit ) Jump up ^ Covin RB , Evans KS ,
Olshock R , Thompson HW ( 2001 ) . `` Acute hemolytic transfusion reaction caused by anti-Coa '' . Immunohematology. 17 ( 2 ) : 45 -- 9 . PMID 15373591 . Jump
up ^ Hoffbrand , A.V. ; P.A.H. Moss ; J.E. Pettit ( 2006 ) . Essential Haematology : 5th Edition . Blackwell Publishing . ISBN 1 - 4051 - 3649 - 9 .
</item 14>

<item 15>
The article compiles country-level ABO/Rh blood-group estimates and ethnic-group ABO frequencies, but warns that its factual accuracy is disputed and sourcing
is uneven. Its listed global averages are O+ 38.67%, A+ 27.42%, B+ 22.02%, AB+ 5.88%, O− 2.55%, A− 1.99%, B− 1.11%, and AB− 0.36%. Group B is most frequent
</item 15>

<item 16>
Acute hemolytic transfusion reaction
Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated
with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may
also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
</item 16>

<item 17>
Blood type distribution by country
Blood.co.uk . Retrieved 2017 - 07 - 30 . Jump up ^ `` Blood Types in the U.S '' . Archived from the original on 2011 - 07 - 19 . Retrieved 2011 - 07 - 19 . CS1
maint : BOT : original - url status unknown ( link ) Jump up ^ `` preguntas - frecuentes '' ( in Spanish ) . Retrieved 2014 - 09 - 23 . Jump up ^ `` Racial and
ethnic distribution of ABO blood types '' . Bloodbook.com . Retrieved 2010 - 08 - 01 . Jump up ^ Blood Transfusion Division , United States Army Medical
Research Laboratory ( 1971 ) . Selected contributions to the literature of blood groups and immunology. 1971 v. 4 .
</item 17>

<item 18>
Acute hemolytic transfusion reaction
the wrong unit of blood being given to the patient ) . Contents ( hide ) 1 Epidemiology 2 Types 2.1 Intravascular haemolysis 2.2 Extravascular haemolysis 3
Signs and symptoms 4 Pathophysiology 4.1 Immune mediated 4.2 Non-immune mediated 5 Diagnosis 5.1 Differential diagnoses 6 Management 7 Prognosis 8 Epidemiology
9 References Epidemiology ( edit ) In the USA in 2011 there were 48 episodes of acute hemolysis due to a mismatch in ABO blood type ( 1 in 495,207 blood
components transfused ) and 168 episodes of hemolysis due to other causes ( 1 in 124,525 blood components transfused ) . In the UK in 2014 there were 18
episodes of hemolysis due to other causes ( 1 in 147,972 blood components transfused ) . Types ( edit ) Acute hemolytic transfusion reactions are divided into
two types .
</item 18>

<item 19>
Acute hemolytic transfusion reaction
, lactated Ringer 's solution or normal saline ) , and osmotic diuresis with mannitol . If DIC is documented and bleeding requires treatment , transfusions of
frozen plasma , pooled cryoprecipitates for fibrinogen , and / or platelet concentrates may be indicated . In case of non-antibody mediated AHR This does not
require rigorous management . Diuresis induced by an infusion of normal saline until the intense red color of hemoglobinuria ceases is usually adequate
treatment . Prognosis ( edit ) The major complication is that the hemoglobin , released by the destruction of red blood cells , may cause acute kidney failure (
also known as the `` oliguric phase '' ) . About 20 deaths occur annually in the US due to AHTR .
</item 19>

<item 20>
Acute hemolytic transfusion reaction
Macrophages then recognise these IgG antibodies and engulf these red blood cells , removing the red blood cells from the blood circulation into liver and spleen
. These red blood cells are then destroyed by macrophages in these organs . Anti-Rh antibodies most commonly directed this type of reaction . This process is
much more controlled when compared with intravascular haemolysis . Liver has adequate capacity in processing the bilirubin . Therefore , jaundice rarely occurs
. Signs and symptoms ( edit ) Early signs are fever , low blood pressure , anxiety , and red - colored urine . Late signs are generalized bleeding , caused by
disseminated intravascular coagulation , and low blood pressure . Laboratory assessment is based on a positive Direct Antiglobulin Test ( DAT ) , a decrease in
serum haptoglobin , and an increase in blood levels of the enzyme lactate dehydrogenase and indirect bilirubin levels . Pathophysiology ( edit ) Immune mediated
( edit ) This may be caused by preformed IgM anti-A , anti-B or both .
</item 20>
=== END ITEM id=3d2ad654f000ab2c ===
