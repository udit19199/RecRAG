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

=== ITEM id=27075f2b3389b587 ===
Gold sentences and facts:
Sentence 0: The Sino - Indian War ( Hindi : भारत - चीन युद्ध Bhārat - Chīn Yuddh ) , also known as the Sino - Indian Border Conflict ( simplified Chinese : 中 印 边境 战争 ; traditional Chinese : 中 印 邊境 戰爭 ; pinyin : Zhōng - Yìn Biānjìng Zhànzhēng ) , was a war between China and India that occurred in 1962 . A disputed Himalayan border was the main pretext for war , but other issues played a role . There had been a series of violent border incidents after the 1959 Tibetan uprising , when India had granted asylum to the Dalai Lama . India initiated a Forward Policy in which it placed outposts along the border , including several north of the McMahon Line , the eastern portion of a Line of Actual Control proclaimed by Chinese Premier Zhou Enlai in 1959 .
  Fact 0.0: The Sino-Indian War is also known as the Sino-Indian Border Conflict.
  Fact 0.1: The Sino-Indian War's Hindi name is भारत - चीन युद्ध (Bhārat - Chīn Yuddh).
  Fact 0.2: The Sino-Indian War's simplified Chinese name is 中印边境战争.
  Fact 0.3: The Sino-Indian War's traditional Chinese name is 中印邊境戰爭.
  Fact 0.4: The Sino-Indian War's pinyin name is Zhōng-Yìn Biānjìng Zhànzhēng.
  Fact 0.5: The Sino-Indian War was a war between China and India.
  Fact 0.6: The Sino-Indian War occurred in 1962.
  Fact 0.7: A disputed Himalayan border was the main pretext for the Sino-Indian War.
  Fact 0.8: Other issues played a role in the Sino-Indian War.
  Fact 0.9: There had been a series of violent border incidents after the 1959 Tibetan uprising.
  Fact 0.10: India had granted asylum to the Dalai Lama at the time of the 1959 Tibetan uprising.
  Fact 0.11: India initiated a Forward Policy.
  Fact 0.12: In its Forward Policy, India placed outposts along the border.
  Fact 0.13: In its Forward Policy, India placed several outposts north of the McMahon Line.
  Fact 0.14: The McMahon Line is the eastern portion of a Line of Actual Control.
  Fact 0.15: The Line of Actual Control was proclaimed by Chinese Premier Zhou Enlai in 1959.

Retrieved items:
<item 1>
Sino-Indian War
The broad language of the act allowed for the arrest of any person simply for having a Chinese surname , Chinese ancestry or a Chinese spouse . The Indian
government incarcerated thousands of Chinese - Indians in an internment camp in Deoli , Rajasthan , where they were held for years without trial . The last
internees were not released until 1967 . Thousands more Chinese - Indians were forcibly deported or coerced to leave India . Nearly all internees had their
properties sold off or looted . Even after their release , the Chinese Indians faced many restrictions in their freedom . They could not travel freely until the
mid-1990s . Later conflicts ( edit ) Main articles : China -- India relations , Nathu La and Cho La incidents , and 1987 Sino - Indian skirmish India also
reported some military conflicts with China after the 1962 war . In late 1967 , there were two incidents in which both countries exchanged fire in Sikkim .
</item 1>

<item 2>
Sino-Indian War
In mid-October , the Communist organ Pravda encouraged peace between India and China . When the Cuban Missile Crisis ended and Mao 's rhetoric changed , however
, Russia reversed course . Confrontation at Thag La ( edit ) In June 1962 , Indian forces established an outpost at Dhola , on the southern slopes of the Thag
La Ridge . Dhola lay north of the McMahon Line but south of the ridges along which India interpreted the McMahon Line to run . In August , China issued
diplomatic protests and began occupying positions at the top of Thag La . On 8 September , a 60 - strong PLA unit descended to the south side of the ridge and
occupied positions that dominated one of the Indian posts at Dhola . Fire was not exchanged , but Nehru said to the media that the Indian Army had instructions
to `` free our territory '' and the troops had been given discretion to use force . On 11 September , it was decided that `` all forward posts and patrols were
given permission to fire on any armed Chinese who entered Indian territory '' .
</item 2>

<item 3>
Sino-Indian War
China 's heavy artillery facing Taiwan could then be moved to Tibet . It took China six to eight months to gather the resources needed for the war , according
to Anil Athale , author of the official Indian history . The Chinese sent a large quantity of non-military supplies to Tibet through the Indian port of Calcutta
. Early incidents ( edit ) Various border conflicts and `` military incidents '' between India and China flared up throughout the summer and autumn of 1962 . In
May , the Indian Air Force was told not to plan for close air support , although it was assessed as being a feasible way to counter the unfavourable ratio of
Chinese to Indian troops . In June , a skirmish caused the deaths of dozens of Chinese troops . The Indian Intelligence Bureau received information about a
Chinese buildup along the border which could be a precursor to war . During June -- July 1962 , Indian military planners began advocating `` probing actions ''
against the Chinese , and accordingly , moved mountain troops forward to cut off Chinese supply lines . According to Patterson , the Indian motives were
threefold : Test Chinese resolve and intentions regarding India .
</item 3>

<item 4>
Sino-Indian War
The Sino - Indian War ( Hindi : भारत - चीन युद्ध Bhārat - Chīn Yuddh ) , also known as the Sino - Indian Border Conflict ( simplified Chinese : 中 印 边境 战争 ;
traditional Chinese : 中 印 邊境 戰爭 ; pinyin : Zhōng - Yìn Biānjìng Zhànzhēng ) , was a war between China and India that occurred in 1962 . A disputed Himalayan
border was the main pretext for war , but other issues played a role . There had been a series of violent border incidents after the 1959 Tibetan uprising ,
when India had granted asylum to the Dalai Lama . India initiated a Forward Policy in which it placed outposts along the border , including several north of the
McMahon Line , the eastern portion of a Line of Actual Control proclaimed by Chinese Premier Zhou Enlai in 1959 .
</item 4>

<item 5>
Sino-Indian War
Xu Yan , prominent Chinese military historian and professor at the PLA 's National Defense University , gives an account of the Chinese leadership 's decision
to go to war . By late September 1962 , the Chinese leadership had begun to reconsider their policy of `` armed coexistence '' , which had failed to address
their concerns with the forward policy and Tibet , and consider a large , decisive strike . On 22 September 1962 , the People 's Daily published an article
which claimed that `` the Chinese people were burning with ' great indignation ' over the Indian actions on the border and that New Delhi could not ' now say
that warning was not served in advance ' . '' Military planning ( edit ) The Indian side was confident war would not be triggered and made little preparations .
India had only two divisions of troops in the region of the conflict . In August 1962 , Brigadier D.K. Palit claimed that a war with China in the near future
could be ruled out . Even in September 1962 , when Indian troops were ordered to `` expel the Chinese '' from Thag La , Maj . General J.S.
</item 5>

<item 6>
Sino-Indian War
What should we do ? We can also set out a few pawns , on our side of the river . If they do n't then cross over , that 's great . If they do cross , we 'll eat
them up ( chess metaphor meaning to take the opponent 's pieces ) . Of course , we can not blindly eat them . Lack of forbearance in small matters upsets great
plans . We must pay attention to the situation . India claims that the motive for the Forward Policy was to cut off the supply routes for Chinese troops posted
in NEFA and Aksai Chin . According to the official Indian history , the forward policy was continued because of its initial success , as it claimed that Chinese
troops withdrew when they encountered areas already occupied by Indian troops . It also claimed that the Forward Policy was having success in cutting out supply
lines of Chinese troops who had advanced South of the McMahon Line , though there was no evidence of such advance before the 1962 war . However , the Forward
Policy rested on the assumption that Chinese forces `` were not likely to use force against any of our posts , even if they were in a position to do so '' .
</item 6>

<item 7>
Sino-Indian War
( March 2017 ) ( Learn how and when to remove this template message ) Sino - Indian War ( 1962 ) Remembering a War : The 1962 India - China Conflict --
Rediff.com . Neville Maxwell : Henderson Brooks Report 1962 Sino - Indian War , Hindustan Times Why India lost the 1962 border war ? -- Tejas Patel War in the
Himalayas : 1962 Indo - Sino Conflict ( includes official war history ) from History Division , Ministry of Defence , Government of India Critical Asian Studies
Article : Sino Indian War 1962 India , China to speed up border dispute talks : 2005 Xinhuanet The Rediff Special / Claude Arpi 1962 War and Its Implications fr
Sino - India Relations Historical maps of the Sino - Indian border ( in Chinese ) Conflict in Kashmir : Selected Internet Resources by the Library , University
of California , Berkeley , USA ; ( ( University of California , Berkeley Library Bibliographies and Web - Bibliographies list ) Frontier India India - China
Section China , India , and the fruits of Nehru 's folly by Venkatesan Vembu , Daily News & Analysis , 6 June
</item 7>

<item 8>
Sino-Indian War
According to Patterson , the Indian motives were threefold : Test Chinese resolve and intentions regarding India . Test whether India would enjoy Soviet backing
in the event of a Sino - Indian war . Create sympathy for India within the U.S. , with whom relations had deteriorated after the Indian annexation of Goa . On
10 July 1962 , 350 Chinese troops surrounded an Indian post in Chushul ( north of the McMahon Line ) but withdrew after a heated argument via loudspeaker . On
22 July , the Forward Policy was extended to allow Indian troops to push back Chinese troops already established in disputed territory . Whereas Indian troops
were previously ordered to fire only in self - defence , all post commanders were now given discretion to open fire upon Chinese forces if threatened . In
August , the Chinese military improved its combat readiness along the McMahon Line and began stockpiling ammunition , weapons and gasoline . Given his
foreknowledge of the coming Cuban Missile Crisis , Mao Zedong was able to persuade Nikita Khrushchev to reverse the Russian policy of backing India , at least
temporarily . In mid-October , the Communist organ Pravda encouraged peace between India and China .
</item 8>

<item 9>
Sino-Indian War
Kaul had then realised that the attack would be desperate and the Indian government tried to stop an escalation into all - out war . Indian troops marching to
Thag La had suffered in the previously unexperienced conditions ; two Gurkha soldiers died of pulmonary edema . On 10 October , an Indian Punjabi patrol of 50
troops to Yumtso La were met by an emplaced Chinese position of some 1,000 soldiers . Indian troops were in no position for battle , as Yumtso La was 16,000
feet ( 4,900 m ) above sea level and Kaul did not plan on having artillery support for the troops . The Chinese troops opened fire on the Indians under their
belief that they were north of the McMahon Line . The Indians were surrounded by Chinese positions which used mortar fire . However , they managed to hold off
the first Chinese assault , inflicting heavy casualties . At this point , the Indian troops were in a position to push the Chinese back with mortar and machine
gun fire . However , Brigadier Dalvi opted not to fire , as it would mean decimating the Rajput who were still in the area of the Chinese regrouping .
</item 9>

<item 10>
Sino-Indian War
The Attack of 1965 was successfully stopped and ceasefire was negotiated under international pressure . In the Indo - Pakistani war of 1971 India won a clear
victory , resulting in liberation of Bangladesh ( formerly East - Pakistan ) . As a result of the war , the Indian government commissioned an investigation ,
resulting in the classified Henderson Brooks -- Bhagat Report on the causes of the war and the reasons for failure . India 's performance in high - altitude
combat in 1962 led to an overhaul of the Indian Army in terms of doctrine , training , organisation and equipment . Neville Maxwell claimed that the Indian role
in international affairs after the border war was also greatly reduced after the war and India 's standing in the non-aligned movement suffered . The Indian
government has attempted to keep the Hendersen - Brooks - Bhagat Report secret for decades , although portions of it have recently been leaked by Neville
Maxwell . According to James Calvin , an analyst from the U.S. Navy , India gained many benefits from the 1962 conflict . This war united the country as never
before .
</item 10>

<item 11>
Sino-Indian War
The Indian forces were undermanned , with only an understrength battalion to support them , while the Chinese troops had three regiments positioned on the north
side of the river . The Indians expected Chinese forces to cross via one of five bridges over the river and defended those crossings . However , the PLA
bypassed the defenders by crossing the shallow October river instead . They formed up into battalions on the Indian - held south side of the river under cover
of darkness , with each battalion assigned against a separate group of Rajputs . At 5 : 14 am , Chinese mortar fire began attacking the Indian positions .
Simultaneously , the Chinese cut the Indian telephone lines , preventing the defenders from making contact with their headquarters . At about 6 : 30 am , the
Chinese infantry launched a surprise attack from the rear and forced the Indians to leave their trenches . The Chinese overwhelmed the Indian troops in a series
of flanking manoeuvres south of the McMahon Line and prompted their withdrawal from Namka Chu . Fearful of continued losses , Indian troops retreated into
Bhutan . Chinese forces respected the border and did not pursue .
</item 11>

<item 12>
Sino-Indian War
India 's Home Minister declared , `` If the Chinese will not vacate the areas occupied by it , India will have to repeat what it did in Goa . India will
certainly drive out the Chinese forces '' , while another member of the Indian Congress Party pronounced , `` India will take steps to end ( Chinese )
aggression on Indian soil just as it ended Portuguese aggression in Goa '' . By mid-1962 , it was apparent to the Chinese leadership that negotiations had
failed to make any progress , and the Forward Policy was increasingly perceived as a grave threat as Delhi increasingly sent probes deeper into border areas and
cut off Chinese supply lines . Foreign Minister Marshal Chen Yi commented at one high - level meeting , `` Nehru 's forward policy is a knife . He wants to put
it in our heart . We can not close our eyes and await death . '' The Chinese leadership believed that their restraint on the issue was being perceived by India
as weakness , leading to continued provocations , and that a major counterblow was needed to stop perceived Indian aggression .
</item 12>

<item 13>
Sino-Indian War
Following the 20 October attack , nothing was heard from Galwan . On 24 October , Indian forces fought hard to hold the Rezang La Ridge , in order to prevent a
nearby airstrip from falling to the Chinese . After realising the magnitude of the attack , the Indian Western Command withdrew many of the isolated outposts to
the south - east . Daulet Beg Oldi was also evacuated , but it was south of the Chinese claim line and was not approached by Chinese forces . Indian troops were
withdrawn in order to consolidate and regroup in the event that China probed south of their claim line . Lull in the fighting ( edit ) By 24 October , the PLA
had entered territory previously administered by India to give the PRC a diplomatically strong position over India . The majority of Chinese forces had advanced
sixteen kilometres south of the control line prior to the conflict . Four days of fighting were followed by a three - week lull . Zhou ordered the troops to
stop advancing as he attempted to negotiate with Nehru . The Indian forces had retreated into more heavily fortified positions around Se La and Bombdi La which
would be difficult to assault .
</item 13>

<item 14>
Sino-Indian War
India 's stance that China withdraw from Aksai Chin caused continual deterioration of the diplomatic situation to the point that internal forces were pressuring
Nehru to take a military stance against China . 1960 meetings to resolve the boundary question ( edit ) In 1960 , based on an agreement between Nehru and Zhou
Enlai , officials from India and China held discussions in order to settle the boundary dispute . China and India disagreed on the major watershed that defined
the boundary in the western sector . The Chinese statements with respect to their border claims often misrepresented the cited sources . The Forward policy (
edit ) At the beginning of 1961 , Nehru appointed General B.M. Kaul as army Chief of General Staff , but he refused to increase military spending and prepare
for a possible war . According to James Barnard Calvin of the U.S. Navy , in 1959 , India started sending Indian troops and border patrols into disputed areas .
This program created both skirmishes and deteriorating relations between India and China . The aim of this policy was to create outposts behind advancing
Chinese troops to interdict their supplies , forcing them north of the disputed line .
</item 14>

<item 15>
Sino-Indian War
Archived ( PDF ) from the original on 26 May 2015 . Jump up ^ Goldman , Jerry ; Stein , Giel ( October 1997 ) . `` The Cuban Missile Crisis , October 18 -- 29
1962 '' . hpol.org . Archived from the original on 18 August 2006 . Retrieved 18 August 2006 . ^ Jump up to : YADAV , Atul , Injustice to the Ahir Martyrs of
the 1962 War Archived 9 May 2007 at the Wayback Machine . Bharat Rakshak , The Tribune . 18 November 1999 Jump up ^ Gangdruk , Chushi , Establishment 22 ,
archived from the original on 7 March 2001 ^ Jump up to : Okoth , Pontian Godfrey ( 2015 ) . USA , India , Africa During and After the Cold War . University of
Nairobi Press . p. 98 . Archived from the original on 23 September 2016 . ^ Jump up to : Malhotra , Inder ( 17 October 2011 ) .
</item 15>

<item 16>
Sino-Indian War
It is noteworthy that the buildup and offensive from China occurred concurrently with the 13 - day Cuban Missile Crisis ( 16 -- 28 October 1962 ) that saw both
the United States and the Soviet Union confronting each other , and India did not receive assistance from either of these world powers until the Cuban Missile
Crisis was resolved . Contents ( hide ) 1 Location 2 Background 2.1 Aksai Chin 2.2 The McMahon Line 3 Events leading up to war 3.1 Tibet and the border dispute
3.2 1960 meetings to resolve the boundary question 3.3 The Forward Policy 3.4 Early incidents 4 Confrontation at Thag La 5 Chinese and Indian preparations 5.1
Motives 5.2 Military planning 6 Chinese offensive 6.1 Eastern theatre 6.2 Western theatre 7 Lull in the fighting 8 Continuation of war 8.1 Eastern theatre 8.2
Western theatre 9 Ceasefire 10 World opinion 11 Involvement of other nations 12 Aftermath 12.1 China 12.2 India 12.2.
</item 16>

<item 17>
Sino-Indian War
The area gained by China in Ladakh has been claimed by India to be 6,475 square kilometres ( 2,500 sq mi ) , and the total area occupied by China has been
estimated to be 14,500 square miles ( 38,000 km ) . For this reason , Nehru did not officially accept the ceasefire offer of the positions of 7 November 1959 ,
but stuck to his earlier demand to return to the positions of 8 September 1962 . -- > World opinion ( edit ) The Chinese military action has been viewed by the
United States as part of the PRC 's policy of making use of aggressive wars to settle its border disputes and to distract both its own population and
international opinion from its internal issues . According to James Calvin from the United States Marine Corps , western nations at the time viewed China as an
aggressor during the China -- India border war , and the war was part of a monolithic communist objective for a world dictatorship of the proletariat . This was
further triggered by Mao Zedong 's views that : `` The way to world conquest lies through Havana , Accra , and Calcutta '' .
</item 17>

<item 18>
Sino-Indian War
The CIA later revealed that at that time the Chinese had neither the fuel nor runways long enough for using their air force effectively in Tibet . Indians in
general became highly sceptical of China and its military . Many Indians view the war as a betrayal of India 's attempts at establishing a long - standing peace
with China and started to question the once popular `` Hindi - Chini bhai - bhai '' ( meaning `` Indians and Chinese are brothers '' ) . The war also put an end
to Nehru 's earlier hopes that India and China would form a strong Asian Axis to counteract the increasing influence of the Cold War bloc superpowers . The
unpreparedness of the army was blamed on Defence Minister Menon , who resigned his government post to allow for someone who might modernise India 's military
further . India 's policy of weaponisation via indigenous sources and self - sufficiency was thus cemented . Sensing a weakened army , Pakistan , a close ally
of China , began a policy of provocation against India by infiltrating Jammu and Kashmir and ultimately triggering the Second Kashmir War with India in 1965 and
Indo - Pakistani war of 1971 .
</item 18>

<item 19>
Sino-Indian War
Unable to reach political accommodation on disputed territory along the 3,225 - kilometre - long Himalayan border , the Chinese launched simultaneous offensives
in Ladakh and across the McMahon Line on 20 October 1962 , coinciding with the Cuban Missile Crisis . Chinese troops advanced over Indian forces in both
theatres , capturing Rezang la in Chushul in the western theatre , as well as Tawang in the eastern theatre . The war ended when China declared a ceasefire on
20 November 1962 , and simultaneously announced its withdrawal to its claimed ' line of actual control ' . The Sino - Indian War is notable for the harsh
mountain conditions under which much of the battle took place , entailing large - scale combat at altitudes of over 4,000 metres ( 14,000 feet ) . The Sino -
Indian War was also noted for the non-deployment of the navy or air force by either the Chinese or Indian side .
</item 19>

<item 20>
Sino-Indian War
However , Indian patrols south of the McMahon line were expelled and suffered casualties in the Chinese attack . Zhou also told Nixon that Chairman Mao ordered
the troops to return to show good faith . The Indian government maintains that the Chinese military could not advance further south due to logistical problems
and the cut - off of resource supplies . While Western nations did not view Chinese actions favourably because of fear of the Chinese and competitiveness ,
Pakistan , which had had a turbulent relationship with India ever since the Indian partition , improved its relations with China after the war . Prior to the
war , Pakistan also shared a disputed boundary with China , and had proposed to India that the two countries adopt a common defence against `` northern ''
enemies ( i.e. China ) , which was rejected by India . However , China and Pakistan took steps to peacefully negotiate their shared boundaries , beginning on 13
October 1962 , and concluding in December of that year . Pakistan also expressed fear that the huge amounts of western military aid directed to India would
allow it to threaten Pakistan 's security in future conflicts .
</item 20>
=== END ITEM id=27075f2b3389b587 ===

=== ITEM id=2c1c3d419c9986fc ===
Gold sentences and facts:
Sentence 0: Edmund Robert Harris (c. 1804 – 27 May 1877) was an English lawyer from Preston, Lancashire, UK who was the principal benefactor of the Harris Museum, Harris Institute or Art School, Harris Technical School and the Harris Orphanage.
  Fact 0.0: Edmund Robert Harris lived c. 1804 to 27 May 1877.
  Fact 0.1: Edmund Robert Harris was an English lawyer.
  Fact 0.2: Edmund Robert Harris was from Preston, Lancashire, UK.
  Fact 0.3: Edmund Robert Harris was the principal benefactor of the Harris Museum.
  Fact 0.4: Edmund Robert Harris was the principal benefactor of the Harris Institute or Art School.
  Fact 0.5: Edmund Robert Harris was the principal benefactor of the Harris Technical School.
  Fact 0.6: Edmund Robert Harris was the principal benefactor of the Harris Orphanage.
Sentence 1: The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
  Fact 1.0: The Harris Museum, Art Gallery & Preston Free Public Library is a museum building in Preston.
  Fact 1.1: The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed building.

Retrieved items:
<item 1>
Hertzberg Clock (San Antonio)
The Hertzberg Clock is an historic landmark and visitor attraction located at the corner of N. St. Mary's and Houston streets in the Bexar County city of San
Antonio in the U.S. state of Texas.

 Installed in 1878 in front of Eli Hertzberg Jewelry Company, it was made by E. Howard & Co. of Boston, Massachusetts.

 The freestanding town clock was donated to the San Antonio Conservation Society in 1982 by the daughters of its original owners, Max and Nell Goodman.

 A 1985 restoration was made possible through donations of time and money from Republicbank San Antonio, John J. Duff, master watchmaker and clockmaker, London
Watch and Clock Company; and Kurt, Ted, and Al Voss, Kurt Voss Metals, Inc.

 The clock is hand wound and maintains time through a series of weights.
</item 1>

<item 2>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 2>

<item 3>
Preston, Wharton County, Texas
Preston is a ghost town in Wharton County in the U.S. state of Texas.

 The one-time settlement was located in the land grant belonging to Old Three Hundred settler John Huff near an important north-south trail.

 During the early years of the Republic of Texas lots were sold and a town took shape.

 Postal service began in 1839 and ceased in 1857.

 The only evidence that a town existed is an old cemetery near Farm to Market Road 1096 (FM 1096) south of Iago.
</item 3>

<item 4>
Imperial War Museum
Imperial War Museums (IWM) is a British national museum organisation with branches at five locations in England, three of which are in London.

 Founded as the Imperial War Museum in 1917, the museum was intended to record the civil and military war effort and sacrifice of Britain and its Empire during
the First World War.

 The museum's remit has since expanded to include all conflicts in which British or Commonwealth forces have been involved since 1914.

 As of 2012, the museum aims "to provide for, and to encourage, the study and understanding of the history of modern war and 'wartime experience'".
</item 4>

<item 5>
Empire State Railway Museum
Established in 1960, the Empire State Railway Museum is a non-profit railroad museum currently located in the historic Ulster & Delaware Phoenicia Railroad
Station, Phoenicia, New York.

 The station was built in 1899 by the U&D, and is one of the few surviving examples left along the line.

 The museum owns a small collection of historic railroad equipment.

 The museum was formerly the publisher of the annual "Steam Railroad Directory" until the 2006 edition, when the title was taken over by Kalmbach Publishing and
now released as the "Tourist Trains Guidebook".
</item 5>

<item 6>
Edmund de Unger
Edmund Robert Anthony de Unger (Hungarian: "Odon Antal Robert de Unger" , b 6 August 1918, Budapest - d 25 January 2011, Ham, Surrey) was a Hungarian-born
property developer and art collector.

 In London he built up the Keir Collection, one of the greatest post-war collections of Islamic art, bequeathed in 2008 to the Pergamon Museum of Islamic Art in
Berlin.

 The arrangement for the museum to curate the collection came to an end in July 2012.

 The collection is now hosted by the Dallas Museum of Art as of May 2014 for a 15-year renewable loan.
</item 6>

<item 7>
Royal Canadian Artillery Museum
The Royal Canadian Artillery Museum, Canada’s National Artillery Museum, is a museum dedicated to telling the complete story of the more than 200,000 Canadian
Gunners who have served Canada in war and peace since 1855.

 The museum is Canada’s National Artillery Museum, a Manitoba Star Attraction and one of the largest military museums in Canada.The Royal Regiment of Canadian
Artillery (RCA) has been a part of the fabric of Canadian history since the earliest days of our nation.

 In 1962, the RCA Museum was established at Canadian Forces Base Shilo in order to preserve and interpret this proud heritage for future generations.
</item 7>

<item 8>
Harris Museum
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
</item 8>

<item 9>
Fisher Hill Reservoir
The Fisher Hill Reservoir and Gatehouse are a historic element of the public water supply for the Greater Boston area.

 The reservoir was located on Fisher Road between Hyslop and Channing Roads in Brookline, Massachusetts, and is now the site of Fisher Hill Reservoir Park.

 It was built in 1886-87 as an early component of the Boston Water Board's expansion of its high service system.

 The gatehouse may have been designed by Arthur Vinal, who also designed the high pumping station at Chestnut Hill Reservoir.

 It is a two-story Richardsonian Romanesque structure, with its first floor finished in stone and its second in brick.

 Brownstone trim is used on the windows and corner quoins, and the voussoirs which form the arches on the first floor.

 There are pipes to the reservoir and down to Chestnut Hill, and gates for controlling access to local the distribution network.

 The building was taken out of service in the 1950s.
</item 9>

<item 10>
Dick Herrick
The Very Rev Richard William Herrick (3 December 1913 - 5 May 1981) was an eminent Anglican priest in the 20th century.

 He was educated at King Edward VI School Retford and Leeds University and was initially a civil servant.

 He was ordained after a period of study at the College of the Resurrection, Mirfield in 1940.

 he held curacies at Duston and Portsea, Portsmouth before being appointed Vicar of St Michael’s, Northampton in 1947, a post he held for a decade.

 He was then a Canon Residentiary of Chelmsford Cathedral until 1978 when he was appointed Provost of Chelmsford.

 He died in post.
</item 10>

<item 11>
J. Robert Donnelly Husky Heritage Sports Museum
The J. Robert Donnelly Husky Heritage Sports Museum is a public museum located on the University of Connecticut's main campus at Storrs, Connecticut.

 The museum documents and celebrates UConn's intercollegiate athletics.

 Opening its doors on January 19, 2002, the 2,700-square-foot museum was named in honor of benefactor and 1940 Connecticut basketball and football captain J.
Robert (Bob) Donnelly (1971-2005).

 Exhibits include national and regional championship trophies, trading cards, photographs, and various sports memorabilia, as well as a six-screen video wall
replaying moments of triumph for the UConn Huskies.

 A life-size fiberglass sculpture of Jonathan the Husky, UConn's mascot, greets visitors at the museum entrance.

 The Connecticut Basketball Rotunda, featuring NCAA championship trophies and life-size cutouts of Ray Allen and Rebecca Lobo, is among the museum's permanent
exhibits.
</item 11>

<item 12>
David Hildebrand Wilson
David Hildebrand Wilson is the co-founder, along with his wife, Diana Wilson, of the enigmatic Museum of Jurassic Technology in Los Angeles, California.

 After high school, Wilson enrolled at Kalamazoo College where he majored in urban entomology with a minor in art.

 He received an MFA in Experimental Animation from the California Institute of the Arts in 1976.

 He was awarded the MacArthur Fellowship and the Creative Capital Moving Image Award in 2001.

 He and his museum are the subject of the book, "Mr. Wilson's Cabinet of Wonder", published in 1995.
</item 12>

<item 13>
Museum of Jurassic Technology
The Museum of Jurassic Technology is a museum located at 9341 Venice Boulevard in the Palms district of Los Angeles, California.

 It was founded by David Hildebrand Wilson and Diana Drake Wilson (husband and wife) in 1988.
</item 13>

<item 14>
Imperial War Museum (disambiguation)
The Imperial War Museum is a British national museum organisation with branches at five locations in England.
</item 14>

<item 15>
Edmund Robert Harris
Edmund Robert Harris (c. 1804 – 27 May 1877) was an English lawyer from Preston, Lancashire, UK who was the principal benefactor of the Harris Museum, Harris
Institute or Art School, Harris Technical School and the Harris Orphanage.
</item 15>

<item 16>
Akademisches Kunstmuseum
Akademisches Kunstmuseum (English:Academic Art Museum) is an art museum in Bonn, Germany.

 It is the oldest museum in Bonn and houses the antique collection of the University of Bonn with more than 500 antique statues and reliefs, and over 2,000
originals.

 It is located in a neoclassical building at the southern end of the Hofgarten, near the Electoral Palace.
</item 16>

<item 17>
Old Palace (York)
The Old Palace in the city of York, North Yorkshire, England, is also known as the Minster Library and is in Dean's Park.

 It houses York Minster’s library and archives as well as the Collections Department and conservation studio.

 Its name is a new one and renders homage to the part of the building that used to be the chapel of the Archbishop of York, which was built in the 13th century.

 It was refurbished in 1810 and shortly thereafter became the home of the Minster library.

 Notable items held in the collection include cathedral records dating to back to 1150 and a copy of the 1631 Wicked Bible.

 It is a Grade I listed building.

 An extension was added in 1998.
</item 17>

<item 18>
Rice Northwest Museum of Rocks and Minerals
The Rice Northwest Museum of Rocks and Minerals is a non-profit museum in Hillsboro, Oregon, United States.

 Located just north of the Sunset Highway on the northern edge of Hillsboro, the earth science museum is in the Portland metropolitan area.

 Opened in 1997, the museum’s collections date to the 1930s with the museum housed in a home built to display the rock and mineral collections of the museum
founders.

 The ranch style home is listed on the National Register of Historic Places, the first of its kind listed in Oregon.

 In 2015 the museum became a Smithsonian Affiliate museum.
</item 18>

<item 19>
HSBC Building (Hong Kong)
HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC
Holdings.

 It is located along the southern side of Statue Square near the location of the old City Hall, Hong Kong (built in 1869, demolished in 1933).

 The previous HSBC building was built in 1935 and pulled down to make way for the current building.

 The address remains as 1 Queen's Road Central (the north facing side of the building was served by Des Voeux Road, which was seashore, making Queen's Road was
the main entrance, in contrast to modern day that usually accessed the bank from Des Voeux Road).

 The building can be reached from Exit K of Central MTR Station and facing Statue Square.
</item 19>

<item 20>
Hanbys Corner, Delaware
The last Hanby to occupy the property, Albert T. Hanby (1881-1947), another son of Samuel, attended West Chester State College before getting his law degree
from Penn Law School.

 Albert became a Philadelphia lawyer and left his farm at Hanby's Corner to be used for the good of "all the children in Delaware".

 He and his wife created a foundation in 1945 to protect the property from further development.

 Today the YMCA operates their Hanby Camp there, and the trust provide scholarships for kids who might not otherwise be able to attend.

 In 2007 that support was over $70,000.
</item 20>
=== END ITEM id=2c1c3d419c9986fc ===

=== ITEM id=ccb89ba8a4306ce6 ===
Gold sentences and facts:
Sentence 0: It was suggested that the interior of the 45 metre ( 147 ft ) wide dome should be covered with a mosaic decoration to make the most of the available light coming through the circular windows of the drum and through the lantern . Brunelleschi had proposed the vault to glimmer with resplendent gold , but his death in 1446 put an end to this project , and the walls of the dome were whitewashed . Grand Duke Cosimo I de ' Medici decided to have the dome painted with a representation of The Last Judgment . This enormous work , 3,600 metres2 ( 38 750 ft2 ) of painted surface , was started in 1568 by Giorgio Vasari and Federico Zuccari and would last till 1579 . The upper portion , near the lantern , representing The 24 Elders of Apoc. 4 was finished by Vasari before his death in 1574 . Federico Zuccari and a number of collaborators , such as Domenico Cresti , finished the other portions : ( from top to bottom ) Choirs of Angels ; Christ , Mary and Saints ; Virtues , Gifts of the Holy Spirit and Beatitudes ; and at the bottom of the cupola : Capital Sins and Hell . These frescoes are considered Zuccari 's greatest work . But the quality of the work is uneven because of the input of different artists and the different techniques . Vasari had used true fresco , while Zuccari had painted in secco . During the restoration work , which ended in 1995 , the entire pictorial cycle of The Last Judgment was photographed with specially designed equipment and all the information collected in a catalogue . All the restoration information along with reconstructed images of the frescos were stored and managed in the Thesaurus Florentinus computer system .
  Fact 0.0: It was suggested that the interior of the 45 metre (147 ft) wide dome should be covered with a mosaic decoration.
  Fact 0.1: The mosaic decoration was suggested to make the most of the available light coming through the circular windows of the drum.
  Fact 0.2: The mosaic decoration was suggested to make the most of the available light coming through the lantern.
  Fact 0.3: Brunelleschi had proposed that the vault glimmer with resplendent gold.
  Fact 0.4: Brunelleschi died in 1446.
  Fact 0.5: Brunelleschi's death in 1446 put an end to the gold vault project.
  Fact 0.6: The walls of the dome were whitewashed.
  Fact 0.7: Grand Duke Cosimo I de' Medici decided to have the dome painted with a representation of The Last Judgment.
  Fact 0.8: The painting of The Last Judgment covers 3,600 square metres (38,750 square feet) of painted surface.
  Fact 0.9: The painting of The Last Judgment was started in 1568 by Giorgio Vasari and Federico Zuccari.
  Fact 0.10: The painting of The Last Judgment would last until 1579.
  Fact 0.11: The upper portion of the painting, near the lantern, represents The 24 Elders of Apoc. 4.
  Fact 0.12: Vasari finished the upper portion of the painting before his death in 1574.
  Fact 0.13: Federico Zuccari and a number of collaborators, such as Domenico Cresti, finished the other portions of the painting.
  Fact 0.14: The other portions, from top to bottom, are Choirs of Angels; Christ, Mary and Saints; Virtues, Gifts of the Holy Spirit and Beatitudes; and at the bottom of the cupola, Capital Sins and Hell.
  Fact 0.15: The frescoes are considered Zuccari's greatest work.
  Fact 0.16: The quality of the work is uneven because of the input of different artists and the different techniques.
  Fact 0.17: Vasari had used true fresco.
  Fact 0.18: Zuccari had painted in secco.
  Fact 0.19: The restoration work ended in 1995.
  Fact 0.20: During the restoration work, the entire pictorial cycle of The Last Judgment was photographed with specially designed equipment.
  Fact 0.21: All the information collected during the restoration was put into a catalogue.
  Fact 0.22: All the restoration information, along with reconstructed images of the frescos, was stored and managed in the Thesaurus Florentinus computer system.

Retrieved items:
<item 1>
Florence Cathedral
Jump up ^ As referenced in `` Cupola di Santa Maria del Fiore : il cantiere di restauro 1980 - 1995 '' , a cura di Cristina Acidini Luchinat e Riccardo Dalla
Negra published by Istituto Poligrafico e Zecca dello Stato ( Roma ) in 1995 ( ISBN 8824039561 ) Jump up ^ Thesaurus Florentinus project page ( in Italian ) ,
Soprintendenza ai Beni Architettonici e Paesaggisitici di Firenze , Ministero dei Beni Culturali References ( edit ) Bartlett , Kenneth R. ( 1992 ) . The
Civilization of the Italian Renaissance . Toronto : D.C. Heath and Company . ISBN 0 - 669 - 20900 - 7 ( Paperback ) . King , Ross ( 2000 ) . Brunelleschi 's
Dome : How a Renaissance Genius Reinvented Architecture . London : Chatto & Windus . Jepson , Tim ( 2001 ) . The National Geographic Traveler , Florence &
Tuscany . National Geographic Society .
</item 1>

<item 2>
Florence Cathedral
Cambridge : Cambridge University Press , 2005 . ISBN 978 - 0 - 521 - 81704 - 2 Wirtz , Rolf C. Kunst & Architektur , Florenz . Könemann , 2005 . ISBN 3 - 8331 -
1576 - 9 . Cupola di Santa Maria del Fiore : il cantiere di restauro 1980 - 1995 , a cura di Cristina Acidini Luchinat e Riccardo Dalla Negra . Istituto
poligrafico e Zecca dello Stato ( Roma ) . 1995 . ISBN 88 - 240 - 3956 - 1 . Library of Congress permalink Devémy , Jean - François ( 2013 ) . Sur les traces de
Filippo Brunelleschi , l'invention de la coupole de Santa Maria del Fiore à Florence . Suresnes : Les Editions du Net . ISBN 978 - 2 - 312 - 01329 - 9 . ( in
line presentation ) Gärtner , Peter J. ( 1998 ) .
</item 2>

<item 3>
Florence Cathedral
Grand Duke Cosimo I de ' Medici decided to have the dome painted with a representation of The Last Judgment . This enormous work , 3,600 metres2 ( 38 750 ft2 )
of painted surface , was started in 1568 by Giorgio Vasari and Federico Zuccari and would last till 1579 . The upper portion , near the lantern , representing
The 24 Elders of Apoc. 4 was finished by Vasari before his death in 1574 . Federico Zuccari and a number of collaborators , such as Domenico Cresti , finished
the other portions : ( from top to bottom ) Choirs of Angels ; Christ , Mary and Saints ; Virtues , Gifts of the Holy Spirit and Beatitudes ; and at the bottom
of the cupola : Capital Sins and Hell . These frescoes are considered Zuccari 's greatest work . But the quality of the work is uneven because of the input of
different artists and the different techniques . Vasari had used true fresco , while Zuccari had painted in secco .
</item 3>

<item 4>
Florence Cathedral
There are two side doors : the Doors of the Canonici ( south side ) and the Door of the Mandorla ( north side ) with sculptures by Nanni di Banco , Donatello ,
and Jacopo della Quercia . The six side windows , notable for their delicate tracery and ornaments , are separated by pilasters . Only the four windows closest
to the transept admit light ; the other two are merely ornamental . The clerestory windows are round , a common feature in Italian Gothic . During its long
history , this cathedral has been the seat of the Council of Florence ( 1439 ) , heard the preachings of Girolamo Savonarola and witnessed the murder of
Giuliano di Piero de ' Medici on Sunday , 26 April 1478 ( with Lorenzo Il Magnifico barely escaping death ) , in the Pazzi conspiracy . Exterior ( edit ) Plan
and structure ( edit ) Plan of the church with various extension phases The cathedral of Florence is built as a basilica , having a wide central nave of four
square bays , with an aisle on either side .
</item 4>

<item 5>
Florence Cathedral
But the façade was still unfinished and would remain so until the 19th century . Façade ( edit ) Façade Façade of the cathedral The original façade , designed
by Arnolfo di Cambio and usually attributed to Giotto , was actually begun twenty years after Giotto 's death . A mid-15th - century pen - and - ink drawing of
this so - called Giotto 's façade is visible in the Codex Rustici , and in the drawing of Bernardino Poccetti in 1587 , both on display in the Museum of the
Opera del Duomo . This façade was the collective work of several artists , among them Andrea Orcagna and Taddeo Gaddi . This original façade was completed in
only its lower portion and then left unfinished . It was dismantled in 1587 - 1588 by the Medici court architect Bernardo Buontalenti , ordered by Grand Duke
Francesco I de ' Medici , as it appeared totally outmoded in Renaissance times . Some of the original sculptures are on display in the Museum Opera del Duomo ,
behind the cathedral .
</item 5>

<item 6>
Florence Cathedral
Vasari had used true fresco , while Zuccari had painted in secco . During the restoration work , which ended in 1995 , the entire pictorial cycle of The Last
Judgment was photographed with specially designed equipment and all the information collected in a catalogue . All the restoration information along with
reconstructed images of the frescos were stored and managed in the Thesaurus Florentinus computer system . Crypt ( edit ) Tomb of Filippo Brunelleschi . The
cathedral underwent difficult excavations between 1965 and 1974 . The archaeological history of this huge area was reconstructed through the work of Dr.
Franklin Toker : remains of Roman houses , an early Christian pavement , ruins of the former cathedral of Santa Reparata and successive enlargements of this
church . Close to the entrance , in the part of the crypt open to the public , is the tomb of Brunelleschi . While its location is prominent , the actual tomb
is simple and humble . That the architect was permitted such a prestigious burial place is proof of the high esteem he was given by the Florentines .
</item 6>

<item 7>
Florence Cathedral
This fresco , transferred on canvas in the 19th century , in the same style as the previous one , is painted in a color resembling marble . However , it is more
richly decorated and gives more the impression of movement . Both frescoes portray the condottieri as heroic figures riding triumphantly . Both painters had
problems when applying in painting the new rules of perspective to foreshortening : they used two unifying points , one for the horse and one for the pedestal ,
instead a single unifying point . Busts of Giotto ( by Benedetto da Maiano ) , Brunelleschi ( by Buggiano - 1447 ) , Marsilio Ficino , and Antonio Squarcialupi
( a most famous organist ) . These busts all date from the 15th and the 16th centuries . Above the main door is the colossal clock face with fresco portraits of
four Prophets or Evangelists by Paolo Uccello ( 1443 ) . This one - handed liturgical clock shows the 24 hours of the hora italica ( Italian time ) , a period
of time ending with sunset at 24 hours .
</item 7>

<item 8>
Florence Cathedral
He was declared the winner over his competitors Lorenzo Ghiberti and Antonio Ciaccheri . His design ( now on display in the Museum Opera del Duomo ) was for an
octagonal lantern with eight radiating buttresses and eight high arched windows . Construction of the lantern was begun a few months before his death in 1446 .
Then , for 15 years , little progress was possible , due to alterations by several architects . The lantern was finally completed by Brunelleschi 's friend
Michelozzo in 1461 . The conical roof was crowned with a gilt copper ball and cross , containing holy relics , by Verrocchio in 1469 . This brings the total
height of the dome and lantern to 114.5 meters ( 375 ft ) . This copper ball was struck by lightning on 17 July 1600 and fell down . It was replaced by an even
larger one two years later . Cupola of the Dome The commission for this bronze ball ( atop the lantern ) went to the sculptor Andrea del Verrocchio , in whose
workshop there was at this time a young apprentice named Leonardo da Vinci .
</item 8>

<item 9>
Florence Cathedral
Above this shrine is the painting Last Supper by the lesser - known Giovanni Balducci . There was also a glass - paste mosaic panel The Bust of Saint Zanobius
by the 16th - century miniaturist Monte di Giovanni , but it is now on display in the Museum Opera del Duomo . Many decorations date from the 16th - century
patronage of the Grand Dukes , such as the pavement in colored marble , attributed to Baccio d'Agnolo and Francesco da Sangallo ( 1520 -- 26 ) . Some pieces of
marble from the façade were used , topside down , in the flooring ( as was shown by the restoration of the floor after the 1966 flooding ) . It was suggested
that the interior of the 45 metre ( 147 ft ) wide dome should be covered with a mosaic decoration to make the most of the available light coming through the
circular windows of the drum and through the lantern . Brunelleschi had proposed the vault to glimmer with resplendent gold , but his death in 1446 put an end
to this project , and the walls of the dome were whitewashed .
</item 9>

<item 10>
Florence Cathedral
Contents ( hide ) 1 History 2 Exterior 2.1 Plan and structure 2.2 Dome 2.3 Façade 3 Main Portal 4 Interior 5 Crypt 6 Other burials 7 See also 8 Notes 9
References 10 Further reading 11 External links History ( edit ) Florence Cathedral Santa Maria del Fiore was built on the site of an earlier cathedral
dedicated to Saint Reparata . The ancient structure , founded in the early 5th century and having undergone many repairs , was crumbling with age , according to
the 14th - century Nuova Cronica of Giovanni Villani , and was no longer large enough to serve the growing population of the city . Other major Tuscan cities
had undertaken ambitious reconstructions of their cathedrals during the Late Medieval period , such as Pisa and particularly Siena where the enormous proposed
extensions were never completed . Giotto 's bell tower ( campanile ) The new church was designed by Arnolfo di Cambio and approved by city council in 1294 . Di
Cambio was also architect of the church of Santa Croce and the Palazzo Vecchio .
</item 10>

<item 11>
Florence Cathedral
The beautiful funeral monument of Antonio d'Orso ( 1323 ) , bishop of Florence , was made by Tino da Camaino , the most important funeral sculptor of his time .
The monumental crucifix , behind the Bishop 's Chair at the high altar , is by Benedetto da Maiano ( 1495 -- 1497 ) . The choir enclosure is the work of the
famous Bartolommeo Bandinelli . The ten - paneled bronze doors of the sacristy were made by Luca della Robbia , who has also two glazed terracotta works inside
the sacristy : Angel with Candlestick and Resurrection of Christ . In the back of the middle of the three apses is the altar of Saint Zanobius , first bishop of
Florence . Its silver shrine , a masterpiece of Ghiberti , contains the urn with his relics . The central compartment shows us one of his miracles , the
reviving of a dead child . Above this shrine is the painting Last Supper by the lesser - known Giovanni Balducci .
</item 11>

<item 12>
Florence Cathedral
As this cathedral was built with funds from the public , some important works of art in this church honour illustrious men and military leaders of Florence :
Lorenzo Ghiberti had a large artistic impact on the cathedral . Ghiberti worked with Filippo Brunelleschi on the cathedral for eighteen years and had a large
number of projects on almost the whole east end . Some of his works were the stained glass designs , the bronze shrine of Saint Zenobius and marble revetments
on the outside of the cathedral . Dante Before the City of Florence by Domenico di Michelino ( 1465 ) . This painting is especially interesting because it shows
us , apart from scenes of the Divine Comedy , a view on Florence in 1465 , a Florence such as Dante himself could not have seen in his time . Funerary Monument
to Sir John Hawkwood by Paolo Uccello ( 1436 ) . This almost monochrome fresco , transferred to canvas in the 19th century , is painted in terra verde , a color
closest to the patina of bronze . Equestrian statue of Niccolò da Tolentino by Andrea del Castagno ( 1456 ) .
</item 12>

<item 13>
Florence Cathedral
70 -- 73 . Jump up ^ King , p. 97 . Jump up ^ Mueller , Tom ( February 10 , 2014 ) . `` Mystery of Florence 's Cathedral Dome May Be Solved '' . National
Geographic Society . Retrieved 31 December 2014 . Jump up ^ NationalGeographic.com 2014 - 02 Il Duomo Tom Mueller Jump up ^ NationalGeographic.com 2014 - 02 Il
Doumo Design Video Jump up ^ King , pp. 105 - 107 . Jump up ^ Gartner , Peter , Filippo Brunelleschi 1377 - 1446 , p 95 . Jump up ^ King , p. 69 . Jump up ^
Paolo Galluzzi , `` Leonard de Vinci , engineer and architect '' , p. 50 Jump up ^ Figures vary . archINFORM gives a 45 m wide tambour , while Santa Maria del
Fiore at Structurae gives a 43 m diameter of the cupola , others as little as 42 m .
</item 13>

<item 14>
Florence Cathedral
The whole façade is dedicated to the Mother of Christ . Main portal ( edit ) The three huge bronze doors date from 1899 to 1903 . They are adorned with scenes
from the life of the Madonna . The mosaics in the lunettes above the doors were designed by Niccolò Barabino . They represent ( from left to right ) : Charity
among the founders of Florentine philanthropic institutions ; Christ enthroned with Mary and John the Baptist ; and Florentine artisans , merchants and
humanists . The pediment above the central portal contains a half - relief by Tito Sarrocchi of Mary enthroned holding a flowered scepter . Giuseppe Cassioli
sculpted the right - hand door . On top of the façade is a series of niches with the twelve Apostles with , in the middle , the Madonna with Child . Between the
rose window and the tympanum , there is a gallery with busts of great Florentine artists . Interior ( edit ) This section needs additional citations for
verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed .
</item 14>

<item 15>
Florence Cathedral
It was the first ' octagonal ' dome in history to be built without a temporary wooden supporting frame . It was one of the most impressive projects of the
Renaissance . During the consecration in 1436 , Guillaume Dufay 's motet Nuper rosarum flores was performed . The structure of this motet was strongly
influenced by the structure of the dome . The Duomo and Baptistery of St. John from Piazza del Duomo The decoration of the exterior of the cathedral , begun in
the 14th century , was not completed until 1887 , when the polychrome marble façade was completed with the design of Emilio De Fabris . The floor of the church
was relaid in marble tiles in the 16th century . The exterior walls are faced in alternate vertical and horizontal bands of polychrome marble from Carrara (
white ) , Prato ( green ) , Siena ( red ) , Lavenza and a few other places . These marble bands had to repeat the already existing bands on the walls of the
earlier adjacent baptistery the Battistero di San Giovanni and Giotto 's Bell Tower .
</item 15>

<item 16>
Florence Cathedral
The two main competitors were two master goldsmiths , Lorenzo Ghiberti and Filippo Brunelleschi , the latter of whom was supported by Cosimo de Medici .
Ghiberti had been the winner of a competition for a pair of bronze doors for the Baptistery in 1401 and lifelong competition between the two remained sharp .
Brunelleschi won and received the commission . Ghiberti , appointed coadjutator , drew a salary equal to Brunelleschi 's and , though neither was awarded the
announced prize of 200 florins , was promised equal credit , although he spent most of his time on other projects . When Brunelleschi became ill , or feigned
illness , the project was briefly in the hands of Ghiberti . But Ghiberti soon had to admit that the whole project was beyond him . In 1423 , Brunelleschi was
back in charge and took over sole responsibility . Work started on the dome in 1420 and was completed in 1436 . The cathedral was consecrated by Pope Eugene IV
on March 25 , 1436 , ( the first day of the year according to the Florentine calendar ) .
</item 16>

<item 17>
Florence Cathedral
minor basilica Architect ( s ) Arnolfo di Cambio Filippo Brunelleschi Emilio De Fabris Architectural type Church Style Italian Gothic , Renaissance , Gothic
Revival Groundbreaking 9 September 1296 Completed 1436 Specifications Length 153 metres ( 502 ft ) Width 90 metres ( 300 ft ) Nave width 38 metres ( 125 ft )
Height 114.5 metres ( 376 ft ) Floor area 8,300 square metres ( 89,000 sq ft ) Materials Marble , brick Administration Archdiocese Archdiocese of Florence
Clergy Archbishop Giuseppe Betori UNESCO World Heritage Site Official name Historic Centre of Florence Type Cultural Criteria i , ii , iii , iv , vi Designated
1982 ( 6th session ) Reference no . 174 State Party Italy Region Europe and North America The Cattedrale di Santa Maria del Fiore ( Italian pronunciation : (
katteˈdraːle di ˈsanta maˈriːa del ˈfjoːre ) ; in English `` Cathedral of Saint Mary of the Flower '' ) is the main church of Florence , Italy .
</item 17>

<item 18>
Florence Cathedral
This timetable was used until the 18th century . This is one of the few clocks from that time that still exist and are in working order . The church is
particularly notable for its 44 stained glass windows , the largest undertaking of this kind in Italy in the 14th and 15th century . The windows in the aisles
and in the transept depict saints from the Old and the New Testament , while the circular windows in the drum of the dome or above the entrance depict Christ
and Mary . They are the work of the greatest Florentine artists of their times , such as Donatello , Lorenzo Ghiberti , Paolo Uccello and Andrea del Castagno .
Christ crowning Mary as Queen , the stained - glass circular window above the clock , with a rich range of coloring , was designed by Gaddo Gaddi in the early
14th century . Donatello designed the stained - glass window ( Coronation of the Virgin ) in the drum of the dome ( the only one that can be seen from the nave
) .
</item 18>

<item 19>
Florence Cathedral
Unsourced material may be challenged and removed . ( July 2012 ) ( Learn how and when to remove this template message ) Interior of the cathedral Huge clock
decorated by Paolo Uccello . Dante and the Divine Comedy . Trompe l'oeil of Niccolò da Tolentino . Vasari 's fresco begun in 1568 , and completed by Federico
Zuccari in 1579 . Detail under the dome . The Last Judgement ( detail ) under the dome . Tomb of Antonio d'Orso by Tino da Camaino . The Gothic interior is vast
and gives an empty impression . The relative bareness of the church corresponds with the austerity of religious life , as preached by Girolamo Savonarola . Many
decorations in the church have been lost in the course of time , or have been transferred to the Museum Opera del Duomo , such as the magnificent cantorial
pulpits ( the singing galleries for the choristers ) of Luca della Robbia and Donatello .
</item 19>

<item 20>
Florence Cathedral
Fascinated by Filippo 's ( Brunelleschi 's ) machines , which Verrocchio used to hoist the ball , Leonardo made a series of sketches of them and , as a result ,
is often given credit for their invention . Leonardo might have also participated in the design of the bronze ball , as stated in the G manuscript of Paris ``
Remember the way we soldered the ball of Santa Maria del Fiore '' . The decorations of the drum gallery by Baccio d'Agnolo were never finished after being
disapproved by no one less than Michelangelo . A huge statue of Brunelleschi now sits outside the Palazzo dei Canonici in the Piazza del Duomo , looking
thoughtfully up towards his greatest achievement , the dome that would forever dominate the panorama of Florence . It is still the largest masonry dome in the
world . The building of the cathedral had started in 1296 with the design of Arnolfo di Cambio and was completed in 1469 with the placing of Verrochio 's copper
ball atop the lantern . But the façade was still unfinished and would remain so until the 19th century .
</item 20>
=== END ITEM id=ccb89ba8a4306ce6 ===
