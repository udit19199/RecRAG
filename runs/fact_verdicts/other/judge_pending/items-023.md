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

=== ITEM id=ff692509f128ba11 ===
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
In 1965 -- 1966 , India fought a War with Pakistan . There was also a severe drought in 1965 . The war led to inflation and the priority was shifted to price
stabilisation . The construction of dams continued . Many cement and fertilizer plants were also built . Punjab began producing an abundance of wheat . Many
primary schools were started in rural areas . In an effort to bring democracy to the grass - root level , Panchayat elections were started and the states were
given more development responsibilities . State electricity boards and state secondary education boards were formed . States were made responsible for secondary
and higher education . State road transportation corporations were formed and local road building became a state responsibility . The target growth rate was 5.6
% , but the actual growth rate was 2.4 % . Due to miserable failure of the Third Plan the government was forced to declare `` plan holidays '' ( from 1966 -- 67
, 1967 -- 68 , and 1968 -- 69 ) . Three annual plans were drawn during this intervening period . During 1966 -- 67 there was again the problem of drought .
</item 1>

<item 2>
Sino-Indian War
The CIA later revealed that at that time the Chinese had neither the fuel nor runways long enough for using their air force effectively in Tibet . Indians in
general became highly sceptical of China and its military . Many Indians view the war as a betrayal of India 's attempts at establishing a long - standing peace
with China and started to question the once popular `` Hindi - Chini bhai - bhai '' ( meaning `` Indians and Chinese are brothers '' ) . The war also put an end
to Nehru 's earlier hopes that India and China would form a strong Asian Axis to counteract the increasing influence of the Cold War bloc superpowers . The
unpreparedness of the army was blamed on Defence Minister Menon , who resigned his government post to allow for someone who might modernise India 's military
further . India 's policy of weaponisation via indigenous sources and self - sufficiency was thus cemented . Sensing a weakened army , Pakistan , a close ally
of China , began a policy of provocation against India by infiltrating Jammu and Kashmir and ultimately triggering the Second Kashmir War with India in 1965 and
Indo - Pakistani war of 1971 .
</item 2>

<item 3>
Five-Year Plans of India
Hydroelectric power projects and five steel plants at Bhilai , Durgapur , and Rourkela were established with the help of Russia , Britain ( the U.K ) and West
Germany respectively . Coal production was increased . More railway lines were added in the north east . The Tata Institute of Fundamental Research and Atomic
Energy Commission of India was established as research institutes . In 1957 a talent search and scholarship program was begun to find talented young students to
train for work in nuclear power . The total amount allocated under the Second Five - Year Plan in India was Rs. 48 billion . This amount was allocated among
various sectors : power and irrigation , social services , communications and transport , and miscellaneous . `` The target growth rate was 4.5 % and the actual
growth rate was 4.27 % . '' Third Plan ( 1961 -- 1966 ) ( edit ) The Third Five - year Plan , stressed agriculture and improvement in the production of wheat ,
but the brief Sino - Indian War of 1962 exposed weaknesses in the economy and shifted the focus towards the defence industry and the Indian Army .
</item 3>

<item 4>
Sino-Indian War
One of the most basic policies for the new Indian government was that of maintaining cordial relations with China , reviving its ancient friendly ties . India
was among the first nations to grant diplomatic recognition to the newly created PRC . At the time , Chinese officials issued no condemnation of Nehru 's claims
or made any opposition to Nehru 's open declarations of control over Aksai Chin . In 1956 , Chinese Premier Zhou Enlai stated that he had no claims over Indian
- controlled territory . He later argued that Aksai Chin was already under Chinese jurisdiction and that the McCartney - MacDonald Line was the line China could
accept . Zhou later argued that as the boundary was undemarcated and had never been defined by treaty between any Chinese or Indian government , the Indian
government could not unilaterally define Aksai Chin 's borders . In 1950 , the Chinese People 's Liberation Army took control of Tibet , which all Chinese
governments regarded as still part of China . Later the Chinese extended their influence by building a road in 1956 -- 67 and placing border posts in Aksai Chin
.
</item 4>

<item 5>
Sino-Indian War
The U.S. nonetheless provided non-combat assistance to Indian forces and planned to send the carrier USS Kitty Hawk to the Bay of Bengal to support India in
case of an air war . Some reports suggest a contradictory response from the U.S. According to former Indian diplomat G. Parthasarathy , `` only after we got
nothing from the US did arms supplies from the Soviet Union to India commence . '' In 1962 , President of Pakistan Ayub Khan made clear to India that Indian
troops could safely be transferred from the Pakistan frontier to the Himalayas . Aftermath ( edit ) China ( edit ) According to the China 's official military
history , the war achieved China 's policy objectives of securing borders in its western sector , as China retained de facto control of the Aksai Chin . After
the war , India abandoned the Forward Policy , and the de facto borders stabilised along the Line of Actual Control . According to James Calvin of Marine Corps
Command and Staff College , even though China won a military victory it lost in terms of its international image .
</item 5>

<item 6>
Five-Year Plans of India
During 1966 -- 67 there was again the problem of drought . Equal priority was given to agriculture , its allied activities , and industrial sector . The
government of India declared `` Devaluation of Rupee '' to increase the exports of the country . The main reasons for plan holidays were the war , lack of
resources , and increase in inflation after that plan holiday was created . Fourth Plan ( 1969 -- 1974 ) ( edit ) At this time Indira Gandhi was the Prime
Minister . The Indira Gandhi government nationalised 14 major Indian banks and the Green Revolution in India advanced agriculture . In addition , the situation
in East Pakistan ( now Bangladesh ) was becoming dire as the Indo - Pakistan War of 1971 and Bangladesh Liberation War took funds earmarked for industrial
development . India also performed the Smiling Buddha underground nuclear test ( Pokhran - 1 ) in Rajasthan on May 18 , 1974 , partially in response to the
United States deployment of the Seventh Fleet in the Bay of Bengal . The fleet had been deployed to warn India against attacking West Pakistan and extending the
war .
</item 6>

<item 7>
Sino-Indian War
China 's first nuclear weapon test in October 1964 and its support of Pakistan in the 1965 India Pakistan War tended to confirm the American view of communist
world objectives , including Chinese influence over Pakistan . Lora Saalman opined in a study of Chinese military publications , that while the war led to much
blame , debates and ultimately acted as causation of military modernisation of India but the war is now treated as basic reportage of facts with relatively
diminished interest by Chinese analysts . India ( edit ) U.S. Ambassador to India John Kenneth Galbraith and Prime Minister Nehru conferring at the time of the
conflict . This photograph was taken by the United States Information Service ( USIS ) and sent to President John F. Kennedy with a letter from Galbraith dated
9 November 1962 . The aftermath of the war saw sweeping changes in the Indian military to prepare it for similar conflicts in the future , and placed pressure
on Indian prime minister Jawaharlal Nehru , who was seen as responsible for failing to anticipate the Chinese attack on India . Indians reacted with a surge in
patriotism and memorials were erected for many of the Indian troops who died in the war .
</item 7>

<item 8>
Sino-Indian War
Mao and the Chinese leadership issued a directive laying out the objectives for the war . A main assault would be launched in the eastern sector , which would
be coordinated with a smaller assault in the western sector . All Indian troops within China 's claimed territories in the eastern sector would be expelled ,
and the war would be ended with a unilateral Chinese ceasefire and withdrawal , followed by a return to the negotiating table . India led the Non-Aligned
Movement , Nehru enjoyed international prestige , and China , with a larger military , would be portrayed as an aggressor . However , he said that a well -
fought war `` will guarantee at least thirty years of peace '' with India , and determined the benefits to offset the costs . China also reportedly bought
significant amount of Indian Rupee currency notes from Hong Kong , supposedly to distribute amongst its soldiers in preparation for the war . On 8 October ,
additional veteran and elite divisions were ordered to prepare to move into Tibet from the Chengdu and Lanzhou military regions . On 12 October , Nehru declared
that he had ordered the Indian army to `` clear Indian territory in the NEFA of Chinese invaders '' and personally met with Kaul , issuing instructions to him .
</item 8>

<item 9>
Five-Year Plans of India
Indian Economy : Problems of development and planning . pune : Wishwa Prakashan . p. 676 . Jump up ^ `` National Development Council approves 12th Five Year
Plan '' . Indian Express . 2012 - 12 - 27 . Retrieved 2013 - 07 - 10 . Jump up ^ ( 1 ) External links ( edit ) Official website of the Planning Commission of
India India topics History Overviews Timeline Years Astronomy Economics Linguistics Maritime Mathematics Metallurgy Military Postal Science and technology
Pre-colonial Stone Age Indus Valley Civilization Vedic period Mahajanapadas Mauryas Middle kingdoms Hoysala Chola Pala Kakatiya Delhi Sultanate Vijayanagara
Mughals Marathas European trade Colonial Princely East India Company Plassey 1857 rebellion British Raj Railways Economy Army Zamindari Bengali renaissance
Political reforms Princely states Partition of Bengal Independence movement 1943 famine World War II Partition Republic Integration Non-Aligned Movement Five -
Year Plans Sino - Indian War Indo - Pakistani wars Green Revolution White Revolution Naxal Insurgency Smiling Buddha Space programme The Emergency Indian Peace
Keeping Force ( IPKF ) Economic
</item 9>

<item 10>
Five-Year Plans of India
The most important feature of this phase was active role of state in all economic sectors . Such a role was justified at that time because immediately after
independence , India was facing basic problems -- deficiency of capital and low capacity to save . The target growth rate was 2.1 % annual gross domestic
product ( GDP ) growth ; the achieved growth rate was 3.6 % the net domestic product went up by 15 % . The monsoon was good and there were relatively high crop
yields , boosting exchange reserves and the per capita income , which increased by 8 % . National income increased more than the per capita income due to rapid
population growth . Many irrigation projects were initiated during this period , including the Bhakra , Hirakud , Mettur Dam and Damodar Valley dams . The World
Health Organization ( WHO ) , with the Indian government , addressed children 's health and reduced infant mortality , indirectly contributing to population
growth . At the end of the plan period in 1956 , five Indian Institutes of Technology ( IITs ) were started as major technical institutions .
</item 10>

<item 11>
Five-Year Plans of India
Contents ( hide ) 1 History 2 First Plan ( 1951 -- 1956 ) 3 Second Plan ( 1956 -- 1961 ) 4 Third Plan ( 1961 -- 1966 ) 5 Fourth Plan ( 1969 -- 1974 ) 6 Fifth
Plan ( 1974 -- 1978 ) 7 Rolling Plan ( 1978 -- 1980 ) 8 Sixth Plan ( 1980 -- 1985 ) 9 Seventh Plan ( 1985 -- 1990 ) 10 Annual Plans ( 1990 -- 1992 ) 11 Eighth
Plan ( 1992 -- 1997 ) 12 Ninth Plan ( 1997 -- 2002 ) 13 Tenth Plan ( 2002 -- 2007 ) 14 Eleventh Plan ( 2007 -- 2012 ) 15 Twelfth Plan ( 2012 -- 2017 ) 16 See
also 17 References 18 External links History ( edit ) Five - Year Plans ( FYPs ) are centralized and integrated national economic programs . Joseph Stalin
implemented the first Five Year Plan in the Soviet Union in the late 1920s .
</item 11>

<item 12>
Sino-Indian War
This war united the country as never before . India got 32,000 square miles ( 8.3 million hectares , 83,000 km ) of disputed territory even if it felt that NEFA
was hers all along . The new Indian republic had avoided international alignments ; by asking for help during the war , India demonstrated its willingness to
accept military aid from several sectors . And , finally , India recognised the serious weaknesses in its army . It would more than double its military manpower
in the next two years and it would work hard to resolve the military 's training and logistic problems to later become the second - largest army in the world .
India 's efforts to improve its military posture significantly enhanced its army 's capabilities and preparedness . This played a role in subsequent wars
against Pakistan . Internment and deportation of Chinese Indians ( edit ) Main article : Persecution of Chinese Indians Soon after the end of the war , the
Indian government passed the Defence of India Act in December 1962 , permitting the `` apprehension and detention in custody of any person ( suspected ) of
being of hostile origin . ''
</item 12>

<item 13>
Five-Year Plans of India
The fleet had been deployed to warn India against attacking West Pakistan and extending the war . The target growth rate was 5.6 % , but the actual growth rate
was 3.3 % . Fifth Plan ( 1974 -- 1978 ) ( edit ) The Fifth Five - Year Plan laid stress on employment , poverty alleviation ( Garibi Hatao ) , and justice . The
plan also focused on self - reliance in agricultural production and defence . In 1978 the newly elected Morarji Desai government rejected the plan . The
Electricity Supply Act was amended in 1975 , which enabled the central government to enter into power generation and transmission . The Indian national highway
system was introduced and many roads were widened to accommodate the increasing traffic . Tourism also expanded . The twenty - point programme was launched in
1975 . It was followed from 1974 to 1979 . The Minimum Needs Programme ( MNP ) was introduced in the first year of the Fifth Five Year Plan ( 1974 -- 78 ) . The
objective of the programme is to provide certain basic minimum needs and thereby improve the living standards of the people .
</item 13>

<item 14>
Sino-Indian War
Mohammed Ali , External Affairs Minister of Pakistan , declared that massive Western aid to India in the Sino - Indian dispute would be considered an unfriendly
act towards Pakistan . As a result , Pakistan made efforts to improve its relations with China . The following year , China and Pakistan peacefully settled
disputes on their shared border , and negotiated the China - Pakistan Border Treaty in 1963 , as well as trade , commercial , and barter treaties . On 2 March
1963 , Pakistan conceded its northern claim line in Pakistani - controlled Kashmir to China in favor of a more southerly boundary along the Karakoram Range .
The border treaty largely set the border along the MacCartney - Macdonald Line . India 's military failure against China would embolden Pakistan to initiate the
Second Kashmir War with India . However , it effectively ended in a stalemate as Calvin states that the Sino - Indian War had caused the previously passive
government to take a stand on actively modernising India 's military . China offered diplomatic support to Pakistan in this war but did not offer military
support .
</item 14>

<item 15>
Sino-Indian War
However , Indian patrols south of the McMahon line were expelled and suffered casualties in the Chinese attack . Zhou also told Nixon that Chairman Mao ordered
the troops to return to show good faith . The Indian government maintains that the Chinese military could not advance further south due to logistical problems
and the cut - off of resource supplies . While Western nations did not view Chinese actions favourably because of fear of the Chinese and competitiveness ,
Pakistan , which had had a turbulent relationship with India ever since the Indian partition , improved its relations with China after the war . Prior to the
war , Pakistan also shared a disputed boundary with China , and had proposed to India that the two countries adopt a common defence against `` northern ''
enemies ( i.e. China ) , which was rejected by India . However , China and Pakistan took steps to peacefully negotiate their shared boundaries , beginning on 13
October 1962 , and concluding in December of that year . Pakistan also expressed fear that the huge amounts of western military aid directed to India would
allow it to threaten Pakistan 's security in future conflicts .
</item 15>

<item 16>
Sino-Indian War
China offered diplomatic support to Pakistan in this war but did not offer military support . In January 1966 , China condemned the Tashkent Agreement between
India and Pakistan as a Soviet - US plot in the region . In the Indo - Pakistani War of 1971 , Pakistan expected China to provide military support , but it was
left alone as India successfully helped the rebels in East Pakistan to found the new nation - state of Bangladesh . Involvement of other nations ( edit ) During
the conflict , Nehru wrote two desperate letters to U.S. President John F. Kennedy , requesting 12 squadrons of fighter jets and a modern radar system . These
jets were seen as necessary to beef up Indian air strength so that air - to - air combat could be initiated safely from the Indian perspective ( bombing troops
was seen as unwise for fear of Chinese retaliatory action ) . Nehru also asked that these aircraft be manned by American pilots until Indian airmen were trained
to replace them . These requests were rejected by the Kennedy Administration ( which was involved in the Cuban Missile Crisis during most of the Sino - Indian
War ) . The U.S.
</item 16>

<item 17>
Five-Year Plans of India
Most communist states and several capitalist countries subsequently have adopted them . China and India both continue to use FYPs , although China renamed its
Eleventh FYP , from 2006 to 2010 , a guideline ( guihua ) , rather than a plan ( jihua ) , to signify the central government 's more hands - off approach to
development . India launched its First FYP in 1951 , immediately after independence under socialist influence of first Prime Minister Jawaharlal Nehru . The
First Five - Year Plan was one of the most important because it had a great role in the launching of Indian development after Independence . Thus , it strongly
supported agriculture production and it also launched the industrialization of the country ( but less than the Second Plan , which focused on heavy industries )
. It built a particular system of mixed economy , with a great role for the public sector ( with an emerging welfare state ) , as well as a growing private
sector ( represented by some personalities as those who published the Bombay Plan ) . First Plan ( 1951 -- 1956 ) ( edit ) This article does not cite any
sources . Please help improve this article by adding citations to reliable sources .
</item 17>

<item 18>
Five-Year Plans of India
Five - Year plans of India - Wikipedia Five - Year plans of India Jump to : navigation , search From 1947 to 2017 , the Indian economy was premised on the
concept of planning . This was carried through the Five - Year Plans , developed , executed , and monitored by the Planning Commission ( 1951 - 2014 ) and the
NITI Aayog ( 2015 - 2017 ) . With the prime minister as the ex-officio chairman , the commission has a nominated deputy chairman , who holds the rank of a
cabinet Minister . Montek Singh Ahluwalia is the last deputy chairman of the commission ( resigned on 26 May 2014 ) . The Twelfth Plan completed its term in
March 2017 . Prior to the Fourth Plan , the allocation of state resources was based on schematic patterns rather than a transparent and objective mechanism ,
which led to the adoption of the Gadgil formula in 1969 . Revised versions of the formula have been used since then to determine the allocation of central
assistance for state plans .
</item 18>

<item 19>
Sino-Indian War
The United States and the United Kingdom supported India 's response . However , the Soviet Union was preoccupied with the Cuban Missile Crisis and did not
offer the support it had provided in previous years . With the backing of other great powers , a 14 November letter by Nehru to Zhou once again rejected his
proposal . Neither side declared war , used their air force , or fully broke off diplomatic relations ; however , the conflict is commonly referred to as a war
. This war coincided with the Cuban Missile Crisis and was viewed by the western nations at the time as another act of aggression by the Communist bloc .
According to Calvin , the Chinese side evidently wanted a diplomatic resolution and discontinuation of the conflict . Continuation of war ( edit ) After Zhou
received Nehru 's letter ( rejecting Zhou 's proposal ) , the fighting resumed on the eastern theatre on 14 November ( Nehru 's birthday ) , with an Indian
attack on Walong , claimed by China , launched from the defensive position of Se La and inflicting heavy casualties on the Chinese . The Chinese resumed
military activity on Aksai Chin and NEFA hours after the Walong battle .
</item 19>

<item 20>
Sino-Indian War
They also allege that Zhou purposefully told Nehru that there were no border issues with India . In 1954 , China and India negotiated the Five Principles of
Peaceful Coexistence , by which the two nations agreed to abide in settling their disputes . India presented a frontier map which was accepted by China , and
the slogan Hindi - Chini bhai - bhai ( Indians and Chinese are brothers ) was popular then . However , Nehru in 1958 , had privately told G. Parthasarathi , the
Indian envoy to China not to trust the Chinese at all and send all communications directly to him , bypassing the Defence Minister VK Krishna Menon since his
communist background clouded his thinking about China . According to Georgia Tech scholar John W Garver , Nehru 's policy on Tibet was to create a strong Sino -
Indian partnership which would be catalysed through agreement and compromise on Tibet . Garver believes that Nehru 's previous actions had given him confidence
that China would be ready to form an `` Asian Axis '' with India .
</item 20>
=== END ITEM id=ff692509f128ba11 ===

=== ITEM id=e48dfe3e6f66d1d6 ===
Gold sentences and facts:
Sentence 0: Costs are associated with particular goods using one of the several formulas , including specific identification , first - in first - out ( FIFO ) , or average cost . Costs include all costs of purchase , costs of conversion and other costs that are incurred in bringing the inventories to their present location and condition . Costs of goods made by the businesses include material , labor , and allocated overhead . The costs of those goods which are not yet sold are deferred as costs of inventory until the inventory is sold or written down in value .
  Fact 0.0: Costs are associated with particular goods using one of several formulas.
  Fact 0.1: The formulas include specific identification.
  Fact 0.2: The formulas include first-in first-out (FIFO).
  Fact 0.3: The formulas include average cost.
  Fact 0.4: Costs include all costs of purchase.
  Fact 0.5: Costs include all costs of conversion.
  Fact 0.6: Costs include other costs that are incurred in bringing the inventories to their present location and condition.
  Fact 0.7: Costs of goods made by businesses include material.
  Fact 0.8: Costs of goods made by businesses include labor.
  Fact 0.9: Costs of goods made by businesses include allocated overhead.
  Fact 0.10: Costs of goods which are not yet sold are deferred as costs of inventory.
  Fact 0.11: Costs of goods which are not yet sold are deferred until the inventory is sold.
  Fact 0.12: Costs of goods which are not yet sold are deferred until the inventory is written down in value.

Retrieved items:
<item 1>
Cost of goods sold
Cost of goods sold may be the same or different for accounting and tax purposes , depending on the rules of the particular jurisdiction . Certain expenses are
included in COGS . Expenses that are included in COGS can not be deducted again as a business expense . COGS expenses include : The cost of products or raw
materials , including freight or shipping charges ; The cost of storing products the business sells ; Direct labor costs for workers who produce the products ;
and Factory overhead expenses . Depreciation Importance of inventories ( edit ) Inventories have a significant effect on profits . A business that makes or buys
goods to sell must keep track of inventories of goods under all accounting and income tax rules . An example illustrates why . Fred buys auto parts and resells
them . In 2008 , Fred buys $100 worth of parts . He sells parts for $80 that he bought for $30 , and has $70 worth of parts left . In 2009 , he sells the
remainder of the parts for $180 . If he keeps track of inventory , his profit in 2008 is $50 , and his profit in 2009 is $110 , or $160 in total .
</item 1>

<item 2>
Cost of goods sold
Her cost of goods sold depends on her inventory method . Under specific identification , the cost of goods sold is 10 + 12 , the particular costs of machines A
and C. If she uses FIFO , her costs are 20 ( 10 + 10 ) . If she uses average cost , her costs are 22 ( ( 10 + 10 + 12 + 12 ) / 4 x 2 ) . If she uses LIFO , her
costs are 24 ( 12 + 12 ) . Thus , her profit for accounting and tax purposes may be 20 , 18 , or 16 , depending on her inventory method . After the sales , her
inventory values are either 20 , 22 or 24 . After year end , Jane decides she can make more money by improving machines B and D. She buys and uses 10 of parts
and supplies , and it takes 6 hours at 2 per hour to make the improvements to each machine . Jane has overhead , including rent and electricity . She calculates
that the overhead adds 0.5 per hour to her costs .
</item 2>

<item 3>
Cost of goods sold
LIFO FIFO Avg . LIFO 40 20 22 24 20 18 16 45 32 31 30 13 14 15 38 32 31 30 6 7 8 Total 123 84 84 84 39 39 39 Write - downs and allowances ( edit ) The value of
goods held for sale by a business may decline due to a number of factors . The goods may prove to be defective or below normal quality standards ( subnormal ) .
The goods may become obsolete . The market value of the goods may simply decline due to economic factors . Where the market value of goods has declined for
whatever reasons , the business may choose to value its inventory at the lower of cost or market value , also known as net realizable value . This may be
recorded by accruing an expense ( i.e. , creating an inventory reserve ) for declines due to obsolescence , etc . Current period net income as well as net
inventory value at the end of the period is reduced for the decline in value . Any property held by a business may decline in value or be damaged by unusual
events , such as a fire .
</item 3>

<item 4>
Cost of goods sold
Other methods may be used to associate overhead costs with particular goods produced . Overhead rates may be standard rates , in which case there may be
variances , or may be adjusted for each set of goods produced . Identification conventions ( edit ) In some cases , the cost of goods sold may be identified
with the item sold . Ordinarily , however , the identity of goods is lost between the time of purchase or manufacture and the time of sale . Determining which
goods have been sold , and the cost of those goods , requires either identifying the goods or using a convention to assume which goods were sold . This may be
referred to as a cost flow assumption or inventory identification assumption or convention . The following methods are available in many jurisdictions for
associating costs with goods sold and goods still on hand : Specific identification . Under this method , particular items are identified , and costs are
tracked with respect to each item . This may require considerable recordkeeping . This method can not be used where the goods or items are indistinguishable or
fungible . Average cost . The average cost method relies on average unit cost to calculate cost of units sold and ending inventory .
</item 4>

<item 5>
Cost of goods sold
Other terms ( edit ) Net sales = gross sales -- ( customer discounts , returns , and allowances ) Gross profit = net sales -- cost of goods sold Operating
profit = gross profit -- total operating expenses Net profit = operating profit -- taxes -- interest Net profit = net sales -- cost of goods sold -- operating
expense -- taxes -- interest See also ( edit ) Cost of Revenue Inventory Average cost method List of business and finance abbreviations Accounting standards
Income tax in the USA References ( edit ) Jump up ^ U.S. Financial Accounting Standards Board ( FASB ) Accounting Standards Codification ASC 330 - 10 - 30 - 1 ;
International Accounting Standards IAS 2 , paragraph 10 . Jump up ^ IAS 2 , paragraph 34 . Jump up ^ This includes manufacturing from parts or raw materials .
Jump up ^ ASC 330 - 10 - 30 - 2 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraph 11 .
</item 5>

<item 6>
Cost of goods sold
Such amount may be different for financial reporting and tax purposes in the United States . Dollar Value LIFO . Under this variation of LIFO , increases or
decreases in the LIFO reserve are determined based on dollar values rather than quantities . Retail inventory method . Resellers of goods may use this method to
simplify recordkeeping . The calculated cost of goods on hand at the end of a period is the ratio of cost of goods acquired to the retail value of the goods
times the retail value of goods on hand . Cost of goods acquired includes beginning inventory as previously valued plus purchases . Cost of goods sold is then
beginning inventory plus purchases less the calculated cost of goods on hand at the end of the period . Example ( edit ) Jane owns a business that resells
machines . At the start of 2009 , she has no machines or parts on hand . She buys machines A and B for 10 each , and later buys machines C and D for 12 each .
All the machines are the same , but they have serial numbers . Jane sells machines A and C for 20 each . Her cost of goods sold depends on her inventory method
.
</item 6>

<item 7>
Cost of goods sold
Both International and U.S. accounting standards require that certain abnormal costs , such as those associated with idle capacity , must be treated as expenses
rather than part of inventory . Discounts that must be deducted from the costs of purchased inventory are the following : Trade discounts ( reduction in the
price of goods that a manufacturer or wholesaler provides to a retailer ) - includes a discount that is always allowed , regardless of the time of payment .
Manufacturer 's rebates -- is based on the dealer 's purchases during the year . Cash discounts ( a reduction in the invoice price that the seller provides if
the dealer pays immediately or within a specified time ) -- it may reduce COGS , or it may be treated separately as gross income . Value added tax is generally
not treated as part of cost of goods sold if it may be used as an input credit or otherwise recoverable from the taxing authority . Cost of goods made by the
business ( edit ) The cost of goods produced in the business should include all costs of production . The key components of cost generally include : Parts , raw
materials and supplies used , Labor , including associated costs such as payroll taxes and benefits , and Overhead of the business allocable to production .
</item 7>

<item 8>
Cost of goods sold
U.S. Internal Revenue Service Publication 334 , Tax Guide for Small Business , pages 27 -- 29 . U.S. Financial Accounting Standards Board ASC 330 . ( hide )
Accounting Type Financial accounting Cost accounting Statements Balance sheet Income statement Cash flow statement Terms Revenue Cost of goods sold Operating
expenses Capital expenditure Depreciation Gross profit Net profit Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_goods_sold&oldid=834402233 '' Categories : Inventory Accounting terminology Costs Sales Hidden categories :
All articles with dead external links Articles with dead external links from April 2018 Webarchive template wayback links Talk Contents About Wikipedia Deutsch
فارسی Bahasa Indonesia עברית Lietuvių 日本 語 Polski Русский Українська 中文 3 more Edit links This page was last edited on 5 April 2018 , at 14 : 57 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 8>

<item 9>
Cost of goods sold
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 9>

<item 10>
Cost of goods sold
The average cost method relies on average unit cost to calculate cost of units sold and ending inventory . Several variations on the calculation may be used ,
including weighted average and moving average . First - In First - Out ( FIFO ) assumes that the items purchased or produced first are sold first . Costs of
inventory per unit or item are determined at the time made or acquired . The oldest cost ( i.e. , the first in ) is then matched against revenue and assigned to
cost of goods sold . Last - In First - Out ( LIFO ) is the reverse of FIFO . Some systems permit determining the costs of goods at the time acquired or made ,
but assigning costs to goods sold under the assumption that the goods made or acquired last are sold first . Costs of specific goods acquired or made are added
to a pool of costs for the type of goods . Under this system , the business may maintain costs under FIFO but track an offset in the form of a LIFO reserve .
Such reserve ( an asset or contra - asset ) represents the difference in cost of inventory under the FIFO and LIFO assumptions . Such amount may be different
for financial reporting and tax purposes in the United States .
</item 10>

<item 11>
Cost of goods sold
Determining costs requires keeping records of goods or materials purchased and any discounts on such purchase . In addition , if the goods are modified , the
business must determine the costs incurred in modifying the goods . Such modification costs include labor , supplies or additional material , supervision ,
quality control and use of equipment . Principles for determining costs may be easily stated , but application in practice is often difficult due to a variety
of considerations in the allocation of costs . Cost of goods sold may also reflect adjustments . Among the potential adjustments are decline in value of the
goods ( i.e. , lower market value than cost ) , obsolescence , damage , etc . When multiple goods are bought or made , it may be necessary to identify which
costs relate to which particular goods sold . This may be done using an identification convention , such as specific identification of the goods , first - in -
first - out ( FIFO ) , or average cost . Alternative systems may be used in some countries , such as last - in - first - out ( LIFO ) , gross profit method ,
retail method , or combinations of these .
</item 11>

<item 12>
Cost of goods sold
The loss of value where the goods are destroyed is accounted for as a loss , and the inventory is fully written off . Generally , such loss is recognized for
both financial reporting and tax purposes . However , book and tax amounts may differ under some systems . Alternative views ( edit ) Alternatives to
traditional cost accounting have been proposed by various management theorists . These include : Throughput Accounting , under the Theory of Constraints , under
which only Totally variable costs are included in cost of goods sold and inventory is treated as investment . Lean accounting , in which most traditional
costing methods are ignored in favor of measuring weekly `` value streams '' . Resource consumption accounting , which discards most current accounting concepts
in favor of proportional costing based on simulations . None of these views conform to U.S. Generally Accepted Accounting Principles or International Accounting
Standards , nor are any accepted for most income or other tax reporting purposes .
</item 12>

<item 13>
Cost of goods sold
Cost of goods sold - wikipedia Cost of goods sold Jump to : navigation , search Accounting Historical cost Constant purchasing power Management Tax Major types
( show ) Auditing Cost Forensic Financial Fund Governmental Management Social Tax Key concepts ( show ) Accounting period Accrual Constant purchasing power
Economic entity Fair value Going concern Historical cost Matching principle Materiality Revenue recognition Unit of account Selected accounts ( show ) Assets
Cash Cost of goods sold Depreciation / Amortization Equity Expenses Goodwill Liabilities Profit Revenue Accounting standards ( show ) Generally - accepted
principles Generally - accepted auditing standards Convergence International Financial Reporting Standards International Standards on Auditing Management
Accounting Principles Financial statements ( show ) Annual report Balance sheet Cash - flow Equity Income Management discussion Notes to the financial
statements Bookkeeping ( show ) Bank reconciliation Debits and credits Double - entry system FIFO and LIFO Journal Ledger / General ledger T accounts Trial
balance Auditing ( show ) Financial Internal Firms Report People and organizations ( show ) Accountants Accounting organizations Luca Pacioli Development ( show
) History Research Positive accounting Sarbanes -- Oxley Act Business portal Cost of goods sold ( COGS ) refers to the carrying value of goods sold during a
particular period .
</item 13>

<item 14>
Cost of goods sold
Jump up ^ 26 USC 263A , 26 CFR 1.263 A-3 ( c ) Archived 2011 - 06 - 12 at the Wayback Machine ... Jump up ^ Presti & Naegele Newsletter FAQ : What is `` cost of
goods sold '' ? Jump up ^ IAS 2 , paragraph 11 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraphs 12 - 14 ; 26 USC 263A ( a ) ( 2 ) ... Jump up ^ ASC 330 -
10 - 30 - 10 . Jump up ^ ASC 330 - 10 - 30 - 9 . Jump up ^ IAS 2 , paragraph 24 . Jump up ^ ASC 330 - 10 - 35 ; IAS 2 , paragraphs 28 - 33 . Further reading (
edit ) Fox , Stephen C , Income Tax in the USA chapter 23 , 2013 edition ISBN 978 - 0 - 9851 - 8233 - 5 , ASIN B00BCSNOGG .
</item 14>

<item 15>
Cost of goods sold
If he deducted all the costs in 2008 , he would have a loss of $20 in 2008 and a profit of $180 in 2009 . The total is the same , but the timing is much
different . Most countries ' accounting and income tax rules ( if the country has an income tax ) require the use of inventories for all businesses that
regularly sell goods they have made or bought . Cost of goods for resale ( edit ) Cost of goods purchased for resale includes purchase price as well as all
other costs of acquisitions , excluding any discounts . Additional costs may include freight paid to acquire the goods , customs duties , sales or use taxes not
recoverable paid on materials used , and fees paid for acquisition . For financial reporting purposes such period costs as purchasing department , warehouse ,
and other operating expenses are usually not treated as part of inventory or cost of goods sold . For U.S. income tax purposes , some of these period costs must
be capitalized as part of inventory . Costs of selling , packing , and shipping goods to customers are treated as operating expenses related to the sale . Both
International and U.S.
</item 15>

<item 16>
Cost of goods sold
She calculates that the overhead adds 0.5 per hour to her costs . Thus , Jane has spent 20 to improve each machine ( 10 / 2 + 12 + ( 6 x 0.5 ) ) . She sells
machine D for 45 . Her cost for that machine depends on her inventory method . If she used FIFO , the cost of machine D is 12 plus 20 she spent improving it ,
for a profit of 13 . Remember , she used up the two 10 cost items already under FIFO . If she uses average cost , it is 11 plus 20 , for a profit of 14 . If she
used LIFO , the cost would be 10 plus 20 for a profit of 15 . In year 3 , Jane sells the last machine for 38 and quits the business . She recovers the last of
her costs . Her total profits for the three years are the same under all inventory methods . Only the timing of income and the balance of inventory differ .
Here is a comparison under FIFO , Average Cost , and LIFO : Cost of Goods Sold -- -- -- Profit -- -- -- Year Sales FIFO Avg .
</item 16>

<item 17>
Cost of goods sold
Costs are associated with particular goods using one of the several formulas , including specific identification , first - in first - out ( FIFO ) , or average
cost . Costs include all costs of purchase , costs of conversion and other costs that are incurred in bringing the inventories to their present location and
condition . Costs of goods made by the businesses include material , labor , and allocated overhead . The costs of those goods which are not yet sold are
deferred as costs of inventory until the inventory is sold or written down in value . Contents ( hide ) 1 Overview 2 Importance of inventories 3 Cost of goods
for resale 4 Cost of goods made by the business 5 Identification conventions 6 Example 7 Write - downs and allowances 8 Alternative views 9 Other terms 10 See
also 11 References 12 Further reading 12.1 Formal guidance Overview ( edit ) Many businesses sell goods that they have bought or produced . When the goods are
bought or produced , the costs associated with such goods are capitalized as part of inventory ( or stock ) of goods . These costs are treated as an expense in
the period the business recognizes income from sale of the goods .
</item 17>

<item 18>
Cost of goods sold
Most businesses make more than one of a particular item . Thus , costs are incurred for multiple items rather than a particular item sold . Determining how much
of each of these components to allocate to particular goods requires either tracking the particular costs or making some allocations of costs . Parts and raw
materials are often tracked to particular sets ( e.g. , batches or production runs ) of goods , then allocated to each item . Labor costs include direct labor
and indirect labor . Direct labor costs are the wages paid to those employees who spend all their time working directly on the product being manufactured .
Indirect labor costs are the wages paid to other factory employees involved in production . Costs of payroll taxes and fringe benefits are generally included in
labor costs , but may be treated as overhead costs . Labor costs may be allocated to an item or set of items based on timekeeping records . Costs of materials
include direct raw materials , as well as supplies and indirect materials . Where non-incidental amounts of supplies are maintained , the taxpayer must keep
inventories of the supplies for income tax purposes , charging them to expense or cost of goods sold as used rather than as purchased .
</item 18>

<item 19>
Cost of goods sold
Horngren , Charles T. , et al. : Cost Accounting : A Managerial Emphasis ISBN 978 - 0 - 1329 - 6064 - 9 ASIN B00B6F3AWI . Kieso , Donald E ; Weygandt , Jerry J.
; and Warfield , Terry D. : Intermediate Accounting , Chapters 8 and 9 . ISBN 978 - 0 - 4705 - 8723 - 2 ASIN B006PKWD8G . Kinney , Michael R. : Cost Accounting
: Foundations and Evolutions . ISBN 978 - 1 - 1119 - 7172 - 4 . Lanen , William , et al. : `` Fundamentals of Cost Accounting . ISBN 978 - 0 - 0735 - 2711 - 6
ASIN B005MR88U0 . Walter , Larry : Principles of Accounting , Chapter 8 , Inventory . Formal guidance ( edit ) International Accounting Standards IAS 2 ,
Inventories . U.S.
</item 19>

<item 20>
Cost of goods sold
Materials and labor may be allocated based on past experience , or standard costs . Where materials or labor costs for a period exceed the expected amount of
standard costs , a variance . Such variances are then allocated among cost of goods sold and remaining inventory at the end of the period . Determining overhead
costs often involves making assumptions about what costs should be associated with production activities and what costs should be associated with other
activities . Traditional cost accounting methods attempt to make these assumptions based on past experience and management judgment as to factual relationships
. Activity based costing attempts to allocate costs based on those factors that drive the business to incur the costs . Overhead costs are often allocated to
sets of produced goods based on the ratio of labor hours or costs or the ratio of materials used for producing the set of goods . Overhead costs may be referred
to as factory overhead or factory burden for those costs incurred at the plant level or overall burden for those costs incurred at the organization level .
Where labor hours are used , a burden rate or overhead cost per hour of labor may be added along with labor costs . Other methods may be used to associate
overhead costs with particular goods produced .
</item 20>
=== END ITEM id=e48dfe3e6f66d1d6 ===

=== ITEM id=5222a0bb9256722f ===
Gold sentences and facts:
Sentence 0: Frederick King Keller (born 1954 in Buffalo, New York) is an American director, producer and screenwriter for film and television.
  Fact 0.0: Frederick King Keller was born in 1954.
  Fact 0.1: Frederick King Keller was born in Buffalo, New York.
  Fact 0.2: Frederick King Keller is an American director.
  Fact 0.3: Frederick King Keller is an American producer.
  Fact 0.4: Frederick King Keller is an American screenwriter.
  Fact 0.5: Frederick King Keller works in film and television.
Sentence 1: Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
  Fact 1.0: Ian Schneider was born on October 3, 1992.
  Fact 1.1: Ian Schneider is an independent American film director.
  Fact 1.2: Ian Schneider is an American screenwriter.

Retrieved items:
<item 1>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 1>

<item 2>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 2>

<item 3>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 3>

<item 4>
The Frost King
"The Frost King" was a short story about King Jack Frost written by 11-year-old Helen Keller.

 Keller's teacher, Anne Sullivan, had mentioned that the autumn leaves were "painted ruby, emerald, gold, crimson, and brown," and Keller, by her own account,
imagined fairies doing the work.

 Keller wrote a story about how a cask of jewels, being transported by fairy servants, had melted in the sun and covered the leaves.

 As a birthday gift, Keller sent the story to Michael Anagnos, head of the Perkins School for the Blind, who published the story in "The Mentor," the Perkins
alumni magazine.

 It was picked up by "The Goodson Gazette", a journal on deaf-blind education, based in Virginia.
</item 4>

<item 5>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 5>

<item 6>
Howie Klein
Howie Klein (born 1950) is an American writer, concert promoter, disc jockey, music producer, record label founder, record label executive, progressive
political activist, and adjunct professor of music.

 He is perhaps best known for his role as President of Reprise Records from 1989 to 2001.

 He appears occasionally as himself in music-related film documentaries and has received accolades for his stance against censorship and for his advocacy of
free speech protection.
</item 6>

<item 7>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 7>

<item 8>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 8>

<item 9>
Klete Keller
Klete D. Keller (born March 21, 1982) is an American former competition swimmer who won medals at the 2000 Summer Olympics and the 2004 Summer Olympics in the
400-meter freestyle and the 4×200-meter freestyle relay.

 In the 4×200-meter freestyle relay, Keller held off a charging Ian Thorpe in the anchor leg to win the race by 0.13 seconds.

 This was the first time Australia had been beaten in the event in over seven years.

 The American relay of Michael Phelps, Ryan Lochte, Peter Vanderkaay, and Keller are undefeated since the Athens games.

 Vanderkaay, Larsen Jensen, Erik Vendt, and Keller make up the core of the premier American mid-distance/distance freestyle swimmers.
</item 9>

<item 10>
Colby Keller
Colby Keller (born October 18, 1980) is an American visual artist, blogger, and pornographic film actor.

 His career in porn film started in 2004 at Sean Cody and has since expanded to include such studios as Cocksure Men, Randy Blue, Titan Men, Falcon, CockyBoys
and Men.com.

 Keller has amassed a large fan base with both his films and his long-standing blog, "The Big Shoe Diaries".

 He has been nominated for a number of awards and in 2013, World of Wonder awarded him the WOWie Award for Best Blog.

 Keller is nominated for 8 2015 Grabby Awards.

 Keller has also appeared in the short, Zolushka, a queer retelling of Cinderella and the popular series Capitol Hill both by the cult filmmaker Wes Hurley.
</item 10>

<item 11>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 11>

<item 12>
Peter Guber
Howard Peter Guber (born March 1, 1942) is an executive, entrepreneur, educator, and author.

 He is Chairman and CEO of Mandalay Entertainment.

 Guber's most recent films from Mandalay Entertainment include "The Kids Are All Right", "Soul Surfer", and "Bernie".

 He has also produced "Batman", "The Witches of Eastwick", and "Flashdance."

 Guber's films have earned over $3 billion worldwide and 50 Academy Award nominations.
</item 12>

<item 13>
Jonathan Kaplan
Jonathan Kaplan (born November 25, 1947) is an American film producer and director.

 His film "The Accused" (1988) earned actress Jodie Foster her first Oscar for Best Actress and was nominated for the Golden Bear at the 39th Berlin
International Film Festival.

 Kaplan received five Emmy nominations for his roles directing and producing "ER".
</item 13>

<item 14>
Ian Schneider
Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
</item 14>

<item 15>
Frederick King Keller
Frederick King Keller (born 1954 in Buffalo, New York) is an American director, producer and screenwriter for film and television.

 He is also credited under the names Frederick K. Keller, Fred K. Keller and Fred Keller.

 He is the son of actor/screenwriter .

 His father was a television pioneer who produced and directed the first weekly dramatic series seen on television.Besides acting and directing in theater his
father also ran several art house movie theaters in Buffalo which the young Fred became intimately involved with and which formed the root of his cinematic
education.
</item 15>

<item 16>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 16>

<item 17>
John Bailey (cinematographer)
John Ira Bailey, A.S.C. (born August 10, 1942) is an American cinematographer and film director best known for his collaborations with directors Paul Schrader,
Lawrence Kasdan, Michael Apted, and Ken Kwapis.

 In August 2017, Bailey was elected President of the Academy of Motion Picture Arts and Sciences for a four-year term.
</item 17>

<item 18>
Barry Sandler
Barry Sandler (born February 23, 1947 in Buffalo, New York) is an American screenwriter and film producer.

 His career has spanned several decades, with the 1980s being his most prolific.

 The openly gay Sandler is perhaps best known for writing the 1982 film "Making Love", the first mainstream Hollywood film to deal seriously with issues of
homosexuality and coming out.

 Sandler discussed "Making Love" in the 1995 documentary film "The Celluloid Closet".
</item 18>

<item 19>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 19>

<item 20>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 20>
=== END ITEM id=5222a0bb9256722f ===
