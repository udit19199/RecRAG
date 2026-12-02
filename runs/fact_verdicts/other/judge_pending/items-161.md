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

=== ITEM id=5480660a21a65238 ===
Gold sentences and facts:
Sentence 0: The Uralic languages ( / jʊəˈrælɪk / ; sometimes called Uralian languages / jʊəˈreɪliən / ) form a language family of 38 languages spoken by approximately 25 million people , predominantly in Northern Eurasia . The Uralic languages with the most native speakers are Hungarian , Finnish , and Estonian , which are the official languages of Hungary , Finland , and Estonia , respectively , and of the European Union . Other Uralic languages with significant numbers of speakers are Erzya , Moksha , Mari , Udmurt , and Komi , which are officially recognized languages in various regions of Russia .
  Fact 0.0: The Uralic languages form a language family.
  Fact 0.1: The Uralic languages are sometimes called Uralian languages.
  Fact 0.2: The Uralic language family has 38 languages.
  Fact 0.3: The Uralic languages are spoken by approximately 25 million people.
  Fact 0.4: The Uralic languages are spoken predominantly in Northern Eurasia.
  Fact 0.5: Hungarian, Finnish, and Estonian are the Uralic languages with the most native speakers.
  Fact 0.6: Hungarian is the official language of Hungary.
  Fact 0.7: Finnish is the official language of Finland.
  Fact 0.8: Estonian is the official language of Estonia.
  Fact 0.9: Hungarian, Finnish, and Estonian are official languages of the European Union.
  Fact 0.10: Erzya, Moksha, Mari, Udmurt, and Komi are other Uralic languages with significant numbers of speakers.
  Fact 0.11: Erzya, Moksha, Mari, Udmurt, and Komi are officially recognized languages in various regions of Russia.

Retrieved items:
<item 1>
Uralic languages
Mutual intelligibility ( edit ) The Estonian philologist Mall Hellam proposed cognate sentences that she asserted to be mutually intelligible among the three
most widely spoken Uralic languages : Finnish , Estonian , and Hungarian : Estonian : Elav kala ujub vee all . Finnish : Elävä kala ui veden alla . Hungarian :
Eleven hal úszik a víz alatt . English : A live fish is swimming underwater . However , linguist Geoffrey Pullum reports that neither Finns nor Hungarians could
understand the other language 's version of the sentence . Comparison ( edit ) No Uralic language has exactly the idealized typological profile of the family .
</item 1>

<item 2>
Uralic languages
and refined in Viitso ( 2000 ) : Finno - Ugric Saamic -- Fennic ( consonant gradation ) Saamic Fennic Eastern Finno - Ugric Mordva ( node ) Mari Permian --
Ugric ( * δ > * l ) Permian Ugric ( * s * š * ś > * ɬ * ɬ * s ) Hungarian Khanty Mansi The grouping of the four bottom - level branches remains to some degree
open to interpretation , with competing models of Finno - Saamic vs. Eastern Finno - Ugric ( Mari , Mordvinic , Permic - Ugric ; * k > ɣ between vowels ,
degemination of stops ) and Finno - Volgaic ( Finno - Saamic , Mari , Mordvinic ; * δ́ > δ between vowels ) vs. Permic - Ugric . Viitso finds no evidence for a
Finno - Permic grouping .
</item 2>

<item 3>
Uralic languages
Classification ( edit ) Relative numbers of speakers of Uralic languages Hungarian 56 % Finnish 20 % Estonian 4.2 % Erzya 2.8 % Moksha 2.5 % Mari 2 % Udmurt 1.9
% Komi 1.6 % Other 8.9 % The Uralic family comprises nine undisputed groups with no consensus classification between them . ( Some of the proposals are listed
in the next section . ) An agnostic approach treats them as separate branches . Obsolete or native names are displayed in italics .
</item 3>

<item 4>
Uralic languages
Uralic languages - wikipedia Uralic languages Jump to : navigation , search Not to be confused with Urali language . This article needs additional citations for
verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( July 2017 ) (
Learn how and when to remove this template message ) Uralic Uralian languages Geographic distribution Central , Eastern , and Northern Europe , North Asia
Linguistic classification One of the world 's primary language families Proto - language Proto - Uralic Subdivisions Finnic Hungarian Khanty Mansi Mari
Mordvinic Permic Sami Samoyedic ISO 639 - 5 urj Glottolog ural1272 Geographical distribution of the Uralic languages The Uralic languages ( / jʊəˈrælɪk / ;
sometimes called Uralian languages / jʊəˈreɪliən / ) form a language family of 38 languages spoken by approximately 25 million people , predominantly in
Northern Eurasia .
</item 4>

<item 5>
Uralic languages
The Uralic languages with the most native speakers are Hungarian , Finnish , and Estonian , which are the official languages of Hungary , Finland , and Estonia
, respectively , and of the European Union . Other Uralic languages with significant numbers of speakers are Erzya , Moksha , Mari , Udmurt , and Komi , which
are officially recognized languages in various regions of Russia . The name `` Uralic '' derives from the fact that the areas where the languages are spoken are
found on both sides of the Ural Mountains . Also , the original homeland ( Urheimat ) is commonly hypothesized to be in the vicinity of the Urals . Finno -
Ugric is sometimes used as a synonym for Uralic , though Finno - Ugric is widely understood to exclude the Samoyedic languages . Scholars who do not accept the
traditional notion that Samoyedic split first from the rest of the Uralic family may treat the terms as synonymous .
</item 5>

<item 6>
Uralic languages
Uralic languages Finnic Estonian Northeastern coastal South Estonian Võro Seto Finnish Kven Meänkieli Ingrian Karelian Karelian proper Livvi Ludic Livonian †
Veps Votic Sami Akkala † Inari Kainuu † Kemi † Kildin Lule Northern Pite Skolt Southern Ter Ume Mordvinic Erzya Moksha Mari Hill Mari Meadow Mari Permic Komi
Zyrian Permyak Yodzyak Udmurt Ugric Hungarian Khanty Mansi Samoyedic Enets Yurats † Nenets Forest Nenets Tundra Nenets Nganasan Kamassian † Mator † Selkup
Others Merya † Meshcherian † Muromian † † indicate extinct languages List of primary language families Africa Afro - Asiatic Austronesian Khoe Kx'a Niger --
Congo Nilo - Saharan ? Tuu Mande ? Songhay ? Ijaw ? Ubangian ? Kadu ? Isolates Bangime Hadza Jalaa Sandawe Kwadi ? Laal ?
</item 6>

<item 7>
Uralic languages
All of these hypotheses are minority views at the present time in Uralic studies . Other comparisons ( edit ) See also : Alternative theories of the Hungarian
language relations Various unorthodox comparisons have been advanced such as Finno - Basque , Hungarian - Etruscan , and Cal - Ugrian . These are considered at
best spurious fringe - theories by specialists . See also ( edit ) Finland portal Hungary portal Languages portal Uralic peoples Finno - Ugric peoples Notes (
edit ) Jump up ^ Hammarström , Harald ; Forkel , Robert ; Haspelmath , Martin , eds. ( 2017 ) . `` Uralic '' . Glottolog 3.0 . Jena , Germany : Max Planck
Institute for the Science of Human History . Jump up ^ Simons , Gary F. ; Fenning , Charles F. `` Uralic '' . Ethnologue . SIL International . Retrieved 14
February 2018 . Jump up ^ Tommola , Hannu ( 2010 ) . `` Finnish among the Finno - Ugrian languages '' . Mood in the Languages of Europe .
</item 7>

<item 8>
Uralic languages
Obsolete or native names are displayed in italics . Finnic ( Fennic , Baltic Finnic , Balto - Finnic , Balto - Fennic ) Hungarian ( Magyar ) Khanty ( Ostyak ,
Handi , Hantõ ) Mansi ( Vogul ) Mari ( Cheremis ) Mordvinic ( Mordvin , Mordvinian ) Permic ( Permian ) Sami ( Saami , Samic , Saamic , Lappic , Lappish )
Samoyedic ( Samoyed ) There is also historical evidence of a number of extinct languages of uncertain affiliation : Merya Muromian Meshcherian ( until 16th
century ? ) Traces of Finno - Ugric substrata , especially in toponymy , in the northern part of European Russia have been proposed as evidence for even more
extinct Uralic languages . Traditional classification ( edit ) All Uralic languages are thought to have descended , through independent processes of language
change , from Proto - Uralic . The internal structure of the Uralic family has been debated since the family was first proposed .
</item 8>

<item 9>
Uralic languages
The internal structure of the Uralic family has been debated since the family was first proposed . Doubts about the validity of most of the proposed higher -
order branchings ( grouping the nine undisputed families ) are becoming more common . A traditional classification of the Uralic languages has existed since the
late 19th century . It has enjoyed frequent adaptation in whole or in part in encyclopedias , handbooks , and overviews of the Uralic family . Donner 's model
is as follows : Ugric ( Ugrian ) Hungarian Ob - Ugric ( Ob Ugrian ) Khanty Mansi Finno - Permic ( Permian - Finnic ) Permic Finno - Volgaic ( Finno - Cheremisic
, Finno - Mari ) Volga - Finnic Mari Mordvinic Finno - Lappic ( Finno - Saamic , Finno - Samic ) Sami Finnic At Donner 's time , the Samoyedic languages were
still poorly known , and he was not able to address their position .
</item 9>

<item 10>
Uralic languages
The Finno - Permic grouping still holds some support , though the arrangement of its subgroups is a matter of some dispute . Mordvinic is commonly seen as
particularly closely related to or part of Finno - Samic . The term Volgaic ( or Volga - Finnic ) was used to denote a branch previously believed to include
Mari , Mordvinic and a number of the extinct languages , but it is now obsolete and considered a geographic classification rather than a linguistic one . Within
Ugric , uniting Mansi with Hungarian rather than Khanty has been a competing hypothesis to Ob - Ugric . Lexical isoglosses ( edit ) Lexicostatistics has been
used in defense of the traditional family tree . A recent re-evaluation of the evidence however fails to find support for Finno - Ugric and Ugric , suggesting
four lexically distinct branches ( Finno - Permic , Hungarian , Ob - Ugric and Samoyedic ) . One alternate proposal for a family tree , with emphasis on the
development of numerals , is as follows : Uralic ( * kektä `` 2 '' ,
</item 10>
=== END ITEM id=5480660a21a65238 ===

=== ITEM id=15dc7250f07351ad ===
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
The CIA later revealed that at that time the Chinese had neither the fuel nor runways long enough for using their air force effectively in Tibet . Indians in
general became highly sceptical of China and its military . Many Indians view the war as a betrayal of India 's attempts at establishing a long - standing peace
with China and started to question the once popular `` Hindi - Chini bhai - bhai '' ( meaning `` Indians and Chinese are brothers '' ) . The war also put an end
to Nehru 's earlier hopes that India and China would form a strong Asian Axis to counteract the increasing influence of the Cold War bloc superpowers . The
unpreparedness of the army was blamed on Defence Minister Menon , who resigned his government post to allow for someone who might modernise India 's military
further . India 's policy of weaponisation via indigenous sources and self - sufficiency was thus cemented . Sensing a weakened army , Pakistan , a close ally
of China , began a policy of provocation against India by infiltrating Jammu and Kashmir and ultimately triggering the Second Kashmir War with India in 1965 and
Indo - Pakistani war of 1971 .
</item 1>

<item 2>
The Sino-Indian War was fought between India and China from 20 October to 21 November 1962, primarily in Aksai Chin and the North-East Frontier Agency (now
Arunachal Pradesh). The conflict ended in a Chinese victory.
</item 2>

<item 3>
China’s 1962 attack on India coincided with the Cuban Missile Crisis, leaving the United States and Soviet Union too preoccupied to assist India until the
crisis ended. Possible motives included undermining Nehru’s prestige, challenging Soviet support for India, and countering perceived encirclement by India, the
U.S., and the USSR. Some accounts suggest China timed its offensive to reduce the risk of outside intervention, though its preparations may have begun before
the crisis.
</item 3>

<item 4>
India established 60 Forward Policy outposts, including 43 north of the McMahon Line, which China saw as expansionist. Chinese counter-encirclement and Indian
probing actions escalated tensions. After the U.S. ruled out a Nationalist attack on China, Beijing shifted artillery from Taiwan toward Tibet and spent six to
eight months preparing supplies. Summer 1962 saw deadly skirmishes and troop buildups. India sought to test China, gauge Soviet support, and win U.S. sympathy;
in July
</item 4>

<item 5>
By mid-1962, negotiations had stalled, while India’s Forward Policy pushed deeper into disputed border areas and disrupted Chinese supply lines. Indian leaders
publicly threatened to expel Chinese forces, invoking India’s action in Goa against Portugal. China viewed these moves as a serious threat and interpreted its
own restraint as encouraging further Indian provocations. Foreign Minister Chen Yi described Nehru’s policy as a “knife,” and Chinese leaders concluded that a
major counterattack was needed to halt what they saw as Indian aggression.
</item 5>

<item 6>
Unable to resolve their Himalayan border dispute, China attacked India in Ladakh and across the McMahon Line on 20 October 1962, capturing Rezang La and Tawang.
China declared a ceasefire on 20 November and withdrew to its claimed Line of Actual Control. Battles occurred in extreme mountain conditions; neither side used
air or naval forces. Later efforts included reopening the Nathu La Silk Road route and plans for border-management talks and resumed army exercises. The war
inspired poems, novels and
</item 6>

<item 7>
The 1962 Sino-Indian War (20 October–21 November) grew from unresolved claims to Aksai Chin and Arunachal Pradesh, sharpened by China’s strategic road through
Aksai Chin, the Dalai Lama’s asylum in India, and Indian forward posts. China, with roughly 80,000 troops against India’s 10,000–12,000, attacked in both
regions, using surprise and mountain routes to overrun positions including Tawang, Rez
</item 7>

<item 8>
The 1962 Sino-Indian War arose from a disputed Himalayan border, amid tensions after India granted asylum to the Dalai Lama and established forward outposts,
including north of the McMahon Line. Later clashes included the Nathu La and Chola incidents, where Chinese forces withdrew, and a bloodless 1987 skirmish.
Agreements in 1993 and 1996 aimed to preserve peace along the Line of Actual Control, but efforts to define it made little progress. In
</item 8>

<item 9>
After India’s 1962 defeat by China, Pakistan warned that Western aid to India would be unfriendly and improved ties with China. The countries settled their
border peacefully, signed treaties, and in 1963 Pakistan ceded territory in Kashmir to China. China backed Pakistan diplomatically, but not militarily, in later
wars; Pakistan was likewise unsupported in 1971. Nehru sought U.S. fighter jets, radar, and pilots during the war, but the Kennedy administration rejected the
requests.
</item 9>

<item 10>
Sino-Indian War
( March 2017 ) ( Learn how and when to remove this template message ) Sino - Indian War ( 1962 ) Remembering a War : The 1962 India - China Conflict --
Rediff.com . Neville Maxwell : Henderson Brooks Report 1962 Sino - Indian War , Hindustan Times Why India lost the 1962 border war ? -- Tejas Patel War in the
Himalayas : 1962 Indo - Sino Conflict ( includes official war history ) from History Division , Ministry of Defence , Government of India Critical Asian Studies
Article : Sino Indian War 1962 India , China to speed up border dispute talks : 2005 Xinhuanet The Rediff Special / Claude Arpi 1962 War and Its Implications fr
Sino - India Relations Historical maps of the Sino - Indian border ( in Chinese ) Conflict in Kashmir : Selected Internet Resources by the Library , University
of California , Berkeley , USA ; ( ( University of California , Berkeley Library Bibliographies and Web - Bibliographies list ) Frontier India India - China
Section China , India , and the fruits of Nehru 's folly by Venkatesan Vembu , Daily News & Analysis , 6 June
</item 10>

<item 11>
After approving a “self-defensive counter-attack,” China launched the Sino-Indian War on 20 October 1962, attacking Indian positions in Aksai Chin and along the
Namka Chu River; fighting also occurred near Nathula Pass. Chinese forces captured disputed territory after four days. In the eastern theatre on 17 November,
they outflanked Se La and Bomdi La via mountain trails, cut supply routes, and isolated 10,000 Indian troops. In the west,
</item 11>

<item 12>
Sino-Indian War
It is noteworthy that the buildup and offensive from China occurred concurrently with the 13 - day Cuban Missile Crisis ( 16 -- 28 October 1962 ) that saw both
the United States and the Soviet Union confronting each other , and India did not receive assistance from either of these world powers until the Cuban Missile
Crisis was resolved . Contents ( hide ) 1 Location 2 Background 2.1 Aksai Chin 2.2 The McMahon Line 3 Events leading up to war 3.1 Tibet and the border dispute
3.2 1960 meetings to resolve the boundary question 3.3 The Forward Policy 3.4 Early incidents 4 Confrontation at Thag La 5 Chinese and Indian preparations 5.1
Motives 5.2 Military planning 6 Chinese offensive 6.1 Eastern theatre 6.2 Western theatre 7 Lull in the fighting 8 Continuation of war 8.1 Eastern theatre 8.2
Western theatre 9 Ceasefire 10 World opinion 11 Involvement of other nations 12 Aftermath 12.1 China 12.2 India 12.2.
</item 12>

<item 13>
China’s 1962 war aims included retaining territory occupied by the PLA and punishing India for its Forward Policy, which Beijing viewed as creeping annexation;
China also perceived Indian efforts to undermine its control of Tibet. India said the policy would protect supply routes, but wrongly assumed China would not
attack its posts. The defeat exposed India’s military unpreparedness, damaged Nehru’s “brotherhood” policy, and prompted criticism and Menon’s resignation.
India avoided using its air force, though China
</item 13>

<item 14>
Sino-Indian War
Xu Yan , prominent Chinese military historian and professor at the PLA 's National Defense University , gives an account of the Chinese leadership 's decision
to go to war . By late September 1962 , the Chinese leadership had begun to reconsider their policy of `` armed coexistence '' , which had failed to address
their concerns with the forward policy and Tibet , and consider a large , decisive strike . On 22 September 1962 , the People 's Daily published an article
which claimed that `` the Chinese people were burning with ' great indignation ' over the Indian actions on the border and that New Delhi could not ' now say
that warning was not served in advance ' . '' Military planning ( edit ) The Indian side was confident war would not be triggered and made little preparations .
India had only two divisions of troops in the region of the conflict . In August 1962 , Brigadier D.K. Palit claimed that a war with China in the near future
could be ruled out . Even in September 1962 , when Indian troops were ordered to `` expel the Chinese '' from Thag La , Maj . General J.S.
</item 14>

<item 15>
Sino-Indian War
Unable to reach political accommodation on disputed territory along the 3,225 - kilometre - long Himalayan border , the Chinese launched simultaneous offensives
in Ladakh and across the McMahon Line on 20 October 1962 , coinciding with the Cuban Missile Crisis . Chinese troops advanced over Indian forces in both
theatres , capturing Rezang la in Chushul in the western theatre , as well as Tawang in the eastern theatre . The war ended when China declared a ceasefire on
20 November 1962 , and simultaneously announced its withdrawal to its claimed ' line of actual control ' . The Sino - Indian War is notable for the harsh
mountain conditions under which much of the battle took place , entailing large - scale combat at altitudes of over 4,000 metres ( 14,000 feet ) . The Sino -
Indian War was also noted for the non-deployment of the navy or air force by either the Chinese or Indian side .
</item 15>

<item 16>
Sino-Indian War
The Sino - Indian War ( Hindi : भारत - चीन युद्ध Bhārat - Chīn Yuddh ) , also known as the Sino - Indian Border Conflict ( simplified Chinese : 中 印 边境 战争 ;
traditional Chinese : 中 印 邊境 戰爭 ; pinyin : Zhōng - Yìn Biānjìng Zhànzhēng ) , was a war between China and India that occurred in 1962 . A disputed Himalayan
border was the main pretext for war , but other issues played a role . There had been a series of violent border incidents after the 1959 Tibetan uprising ,
when India had granted asylum to the Dalai Lama . India initiated a Forward Policy in which it placed outposts along the border , including several north of the
McMahon Line , the eastern portion of a Line of Actual Control proclaimed by Chinese Premier Zhou Enlai in 1959 .
</item 16>

<item 17>
Sino-Indian War
China 's heavy artillery facing Taiwan could then be moved to Tibet . It took China six to eight months to gather the resources needed for the war , according
to Anil Athale , author of the official Indian history . The Chinese sent a large quantity of non-military supplies to Tibet through the Indian port of Calcutta
. Early incidents ( edit ) Various border conflicts and `` military incidents '' between India and China flared up throughout the summer and autumn of 1962 . In
May , the Indian Air Force was told not to plan for close air support , although it was assessed as being a feasible way to counter the unfavourable ratio of
Chinese to Indian troops . In June , a skirmish caused the deaths of dozens of Chinese troops . The Indian Intelligence Bureau received information about a
Chinese buildup along the border which could be a precursor to war . During June -- July 1962 , Indian military planners began advocating `` probing actions ''
against the Chinese , and accordingly , moved mountain troops forward to cut off Chinese supply lines . According to Patterson , the Indian motives were
threefold : Test Chinese resolve and intentions regarding India .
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
Sino-Indian War
However , Indian patrols south of the McMahon line were expelled and suffered casualties in the Chinese attack . Zhou also told Nixon that Chairman Mao ordered
the troops to return to show good faith . The Indian government maintains that the Chinese military could not advance further south due to logistical problems
and the cut - off of resource supplies . While Western nations did not view Chinese actions favourably because of fear of the Chinese and competitiveness ,
Pakistan , which had had a turbulent relationship with India ever since the Indian partition , improved its relations with China after the war . Prior to the
war , Pakistan also shared a disputed boundary with China , and had proposed to India that the two countries adopt a common defence against `` northern ''
enemies ( i.e. China ) , which was rejected by India . However , China and Pakistan took steps to peacefully negotiate their shared boundaries , beginning on 13
October 1962 , and concluding in December of that year . Pakistan also expressed fear that the huge amounts of western military aid directed to India would
allow it to threaten Pakistan 's security in future conflicts .
</item 19>

<item 20>
Sino-Indian War
India 's stance that China withdraw from Aksai Chin caused continual deterioration of the diplomatic situation to the point that internal forces were pressuring
Nehru to take a military stance against China . 1960 meetings to resolve the boundary question ( edit ) In 1960 , based on an agreement between Nehru and Zhou
Enlai , officials from India and China held discussions in order to settle the boundary dispute . China and India disagreed on the major watershed that defined
the boundary in the western sector . The Chinese statements with respect to their border claims often misrepresented the cited sources . The Forward policy (
edit ) At the beginning of 1961 , Nehru appointed General B.M. Kaul as army Chief of General Staff , but he refused to increase military spending and prepare
for a possible war . According to James Barnard Calvin of the U.S. Navy , in 1959 , India started sending Indian troops and border patrols into disputed areas .
This program created both skirmishes and deteriorating relations between India and China . The aim of this policy was to create outposts behind advancing
Chinese troops to interdict their supplies , forcing them north of the disputed line .
</item 20>
=== END ITEM id=15dc7250f07351ad ===

=== ITEM id=4935a6e3a086d7fb ===
Gold sentences and facts:
Sentence 0: After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just as Meredith and Yang are approaching .
  Fact 0.0: After their plane crashes in the woods, six doctors desperately fight to stay alive.
  Fact 0.1: Dr. Meredith Grey is played by Ellen Pompeo.
  Fact 0.2: Dr. Lexie Grey is played by Chyler Leigh.
  Fact 0.3: Dr. Cristina Yang is played by Sandra Oh.
  Fact 0.4: Dr. Arizona Robbins is played by Jessica Capshaw.
  Fact 0.5: Dr. Derek Shepherd is played by Patrick Dempsey.
  Fact 0.6: Dr. Mark Sloan is played by Eric Dane.
  Fact 0.7: Meredith is relatively unscathed.
  Fact 0.8: The other doctors have serious injuries.
  Fact 0.9: The pilot, Jerry (played by James LeGros), has a major spine injury.
  Fact 0.10: Yang dislocates her arm.
  Fact 0.11: Robbins' femur is broken and sticking through the skin.
  Fact 0.12: Sloan has serious internal injuries.
  Fact 0.13: Initially, adrenaline keeps Sloan on his feet.
  Fact 0.14: Shepherd is sucked out the side of the plane and awakens alone in the woods.
  Fact 0.15: Shepherd's mangled hand was pushed through the door of the plane.
  Fact 0.16: No one is in as bad shape as Lexie.
  Fact 0.17: Lexie is crushed under a piece of the plane.
  Fact 0.18: While Meredith searches for Shepherd, Yang and Sloan try to move the debris off Lexie.
  Fact 0.19: Eventually, Yang and Sloan realize they cannot save Lexie.
  Fact 0.20: Sloan holds Lexie's hand while she dies.
  Fact 0.21: Sloan tells Lexie that he loves her.
  Fact 0.22: Sloan tells Lexie about the life the two were meant to have together.
  Fact 0.23: Lexie dies with a smile on her face.
  Fact 0.24: Meredith and Yang are approaching just as Lexie dies.
Sentence 1: `` Flight '' is the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in the United States on May 17 , 2012 . In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged .
  Fact 1.0: 'Flight' is the twenty-fourth and final episode of the eighth season of the American television medical drama Grey's Anatomy.
  Fact 1.1: 'Flight' is the show's 172nd episode overall.
  Fact 1.2: 'Flight' was written by series creator Shonda Rhimes.
  Fact 1.3: 'Flight' was directed by Rob Corn.
  Fact 1.4: 'Flight' was originally broadcast on the American Broadcasting Company (ABC) in the United States on May 17, 2012.
  Fact 1.5: In the episode, six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive.
  Fact 1.6: In the episode, Dr. Lexie Grey (played by Chyler Leigh) ultimately dies.
  Fact 1.7: Other storylines occur in Seattle.
  Fact 1.8: Dr. Richard Webber (played by James Pickens, Jr.) plans his annual dinner for the departing residents.
  Fact 1.9: Dr. Owen Hunt (played by Kevin McKidd) fires Dr. Teddy Altman (played by Kim Raver).
  Fact 1.10: Dr. Miranda Bailey (played by Chandra Wilson) gets engaged.

Retrieved items:
<item 1>
Flight (Grey's Anatomy)
Everybody was very accommodating -- the crew , cast . And I opted to stay underneath ( the wreckage ) for the most part over two days rather than trying to get
in and out . '' In regard to the episode , Rhimes commented before it originally aired that it was difficult to write , largely because of the death of a main
character . She compared it to writing the season six finale , by explaining that the former was `` more painful '' to write . After the episode aired , Rhimes
repeated in a tweet that it was hard for her to write the finale , adding : `` I did not enjoy it . It made me sick and it made me sad . '' Rhimes also
explained the departure of Leigh , whose character died after the plane crash , by saying that the two came to an agreement on the decision to kill Lexie ,
after extensive discussion . Speaking of Raver 's departure whose character left Seattle Grace for MEDCOM , Rhimes elaborated that Raver was offered a contract
renewal , but declined . Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' .
</item 1>

<item 2>
Flight (Grey's Anatomy)
I mean , how awful was it to watch one of Grey 's longest - running characters pass away so quickly -- and rather unceremoniously ? I get that Ms. Rhimes had to
do what she had to do -- and every show needs to be shaken up once in a while -- but I do n't love that Lexie was the one to die . Could it have been someone
less important somehow ? I guess it would have been too obvious to do Kepner . And you probably just do n't kill off a hottie like Mark Sloan , right ? ''
Stransky also complained about Robbins ' screams at the beginning of the episode , but enjoyed Bailey 's story . In an Entertainment Weekly poll that judged all
the television season finales of the year , Lexie 's death was voted the `` Top Tissue Moment '' , while Robbins ' injured leg and Shepherd 's mangled hand were
voted the `` Most Disturbing Image '' . The ending of the episode was also considered as the `` Best Ending to an Otherwise So - So Season '' .
</item 2>

<item 3>
Flight (Grey's Anatomy)
Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) . `` ' Grey 's Anatomy 's ' Shonda Rhimes on the Deadly Finale : ' We 're Literally Saying Goodbye to People '
'' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 22 , 2012 . ^ Jump up to : Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' creator
Shonda Rhimes : ' Finale made me sick and sad ' '' . Digital Spy . Nat Mags . Retrieved July 22 , 2012 . ^ Jump up to : Bibel , Sara ( May 18 , 2012 ) . ``
Thursday Final Ratings : ' American Idol ' , ' Grey 's Anatomy ' , ' 30 Rock ' Adjusted Up ; ' Touch ' , ' Scandal ' Adjusted Dow '' . TV by the Numbers .
Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Kondolojy , Amanda ( May 11 , 2012 ) .
</item 3>

<item 4>
Flight (Grey's Anatomy)
Owen Hunt ( Kevin McKidd ) , the chief of surgery , fires her to free her from the hospital where her husband died . As the episode ends , Hunt picks up his
messages to discover the surgical team never made it to Boise . The residents , finally excited to celebrate at Webber 's dinner , are left waiting for their
stranded friends . The remaining crash survivors are left struggling to stay awake as their last match goes out . In the closing monologue , Meredith repeats
the opening to the speech that Webber gave in the pilot episode of the series . Production ( edit ) `` It was so hard . It was physically and emotionally
challenging because you 're constantly at extremely high stakes . The physicality for Cristina , she had to do a lot of things with one arm , and I had to do a
lot of things with one shoe . You 're running around the mountain with one shoe and one arm basically and doing things that way . And it 's like we 've had this
cushy time on stages and in the hospital . But being out in the open on the side of a mountain was exhilarating ; you can not beat location work .
</item 4>

<item 5>
Flight (Grey's Anatomy)
Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo , ... TV Season
Finale Awards : YOUR 2012 Winners ! Photo 16 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 )
. `` Best ( Presumed ) Death '' . Entertainment Weekly . Time Inc . Retrieved July 22 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Best
Non-romantic Cliffhanger '' . Entertainment Weekly . Time Inc . Retrieved July 22 , 2012 . Jump up ^ Bierley , Mandi ( May 29 , 2012 ) . `` Biggest Regret That
I Did n't See It , I Just Heard or Read About It '' . Entertainment Weekly . Time Inc .
</item 5>

<item 6>
Flight (Grey's Anatomy)
Retrieved December 16 , 2012 . External links ( edit ) `` Flight '' at ABC.com `` Flight '' on IMDb `` Flight '' at TV.com ( hide ) Grey 's Anatomy episodes
Season 1 `` A Hard Day 's Night '' `` If Tomorrow Never Comes '' Season 2 `` Into You Like a Train '' `` It 's the End of the World '' `` As We Know It '' ``
Losing My Religion '' Season 3 `` Time Has Come Today '' `` I Am a Tree '' `` Great Expectations '' `` Wishin ' and Hopin ' '' `` Did n't We Almost Have It All
? ''
</item 6>

<item 7>
Flight (Grey's Anatomy)
at 14 : 48 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Flight (Grey's Anatomy)
In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler
Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing
residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged . The episode marked
Leigh 's and Raver 's final appearance to the series . Exterior filming of the accident took place at Big Bear Lake , California . Jason George reprised his
role as a guest star , whereas James LeGros made his first appearance . The episode opened to mixed reviews from television critics , with some criticizing the
death of Lexie , but praising Leigh 's performance , in addition to Ellen Pompeo ( Dr. Meredith Grey ) 's and Eric Dane ( Dr. Mark Sloan ) 's .
</item 8>

<item 9>
Flight (Grey's Anatomy)
Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James
LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal
injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand
having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith
searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand
while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just
as Meredith and Yang are approaching . Lexie 's death devastates Meredith , who is still desperately trying to find her husband .
</item 9>

<item 10>
Flight (Grey's Anatomy)
Flight ( Grey 's Anatomy ) - wikipedia Flight ( Grey 's Anatomy ) Jump to : navigation , search `` Flight '' Grey 's Anatomy episode Shepherd 's mangled hand ,
following an aviation accident . Episode no . Season 8 Episode 24 Directed by Rob Corn Written by Shonda Rhimes Featured music `` Featherstone '' `` Graveyard
'' Original air date May 17 , 2012 ( 2012 - 05 - 17 ) Running time 43 minutes Guest appearance ( s ) Jason George as Dr. Ben Warren James LeGros as Jerry
Episode chronology ← Previous `` Migration '' Next → `` Going , Going , Gone '' Grey 's Anatomy ( season 8 ) List of Grey 's Anatomy episodes `` Flight '' is
the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It
was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in
the United States on May 17 , 2012 .
</item 10>

<item 11>
Flight (Grey's Anatomy)
Grey 's Anatomy has once again managed to shock with its season finale . '' While she appreciated the `` realism and authenticity that Grey 's is known for '' ,
she found the episode was `` almost too much '' as it was `` extremely gory and difficult to watch , initially because of the grisly wounds '' but later because
of the `` heavy and emotional things that transpired '' . She thought Pompeo gave one of her best performances when her character learned that her sister was
dead . Digital Spy 's Ben Lee found Leigh 's and Dane 's performances `` phenomenal '' and added that he had probably never seen a better performance from Dane
. He described the moment the two actors shared as `` truly poignant '' . To him , Lexie 's death felt like a finale , which was thus too early . As for what
was happening in Seattle Grace , he thought it was `` a bit pointless '' and `` uninteresting '' except Altman 's departure , which he deemed `` the most
significant moment at the hospital '' . Entertainment Weekly 's Tanner Stransky commented of Lexie 's death : `` It was an intense death .
</item 11>

<item 12>
Flight (Grey's Anatomy)
`` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' . Digital Spy . Nat Mags . Retrieved May 22 , 2012 . Jump up ^ Stransky , Tanner ( May
18 , 2012 ) . `` ' Grey 's Anatomy ' season finale recap : A Grey Goes Down '' . Entertainment Weekly . Time Inc . Retrieved May 22 , 2012 . Jump up ^ Bierly ,
Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Chyler Leigh , ... TV Season Finale Awards : YOUR 2012 Winners ! Photo 9 of 20 '' . Entertainment Weekly . Time
Inc . Retrieved June 17 , 2012 . Jump up ^ Bierly , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo TV Season Finales TV Season Finale Awards : YOUR
2012 Winners ! Photo 12 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 .
</item 12>

<item 13>
Flight (Grey's Anatomy)
Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' . The episode received mixed reviews among television critics , and it outperformed
the previous episode in terms of both viewership and ratings . `` Flight '' was originally broadcast on May 17 , 2012 in the United States on the American
Broadcasting Company ( ABC ) . The episode was watched in the United States by a total of 11.44 million people , a 16.5 % ( 1.62 million ) increase from the
previous episode `` Migration '' , which garnered 9.82 million viewers . In terms of viewership , `` Flight '' ranked fourth for the night , behind the season
finales of Fox 's American Idol , and CBS 's Person of Interest and The Mentalist . In terms of Grey 's Anatomy 's other season finales , the episode was the
show 's second least - viewed finale , just behind the seventh season 's , which garnered 9.89 million viewers .
</item 13>

<item 14>
Flight (Grey's Anatomy)
`` Thursday Final Ratings : ' Big Bang Theory ' , ' Idol ' , ' Vampire Diaries ' , ' Office ' , ' Secret Circle ' , ' Grey 's ' Adjusted Up ; ' Touch ' , '
Scandal ' Adjusted Down '' . TV by the Numbers . Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Seidman , Robert ( May 20 , 2011 ) . `` Thursday Final
Ratings : ' American Idol , ' ' Big Bang , ' ' The Office , ' ' Grey 's , ' ' Mentalist ' Adjusted Up '' . TV by the Numbers . Zap2it . Retrieved May 21 , 2011
. Jump up ^ Lane , Tanya ( May 21 , 2012 ) . `` Grey 's Anatomy Season Finale Review : Tears and Gore Galore '' . Poptimal . Retrieved May 22 , 2012 . Jump up ^
Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' .
</item 14>

<item 15>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 15>

<item 16>
Flight (Grey's Anatomy)
Lexie 's death was also nominated under the `` Best ( Presumed ) Death '' category , while the plane crash 's aftermath was nominated as the `` Best
Non-romantic Cliffhanger '' , and the episode in entirety was nominated for the special award for `` Biggest Regret That I Did n't See It , I Just Heard or Read
About It '' . Entertainment Weekly later named the scene where Meredith is crying one of the best crying scenes of 2012 . In TVLine 's review of 2012 , Lexie 's
death was runner - up for `` Biggest Tearjerker '' . The episode is nominated at the NAACP Image Awards under the Outstanding Writing in a Dramatic Series
category for Rhimes . References ( edit ) Jump up ^ Goldberg , Lesley ( June 25 , 2012 ) . `` Emmys 2012 : ' Grey 's Anatomy 's ' Sandra Oh on Cristina 's
Emotional Season '' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 21 , 2012 . Jump up ^ Writer : Rhimes , Shonda .
</item 16>

<item 17>
Flight (Grey's Anatomy)
Jump up ^ Writer : Rhimes , Shonda . Director : Corn , Rob ( May 17 , 2012 ) . `` Flight '' . Grey 's Anatomy . Season 8 . American Broadcasting Company . Jump
up ^ `` Season 8 , Episode : 24 `` Flight '' Music `` . TV Fanatic . SheKnows Entertainment . Retrieved July 22 , 2012 . Jump up ^ Dos Santos , Kristin ( May 1
, 2012 ) . `` Spoiler Chat Daily : American Horror Story Season Two Scoop ! Plus , Grey 's , True Blood and More ! '' . E ! Online . NBCUniversal . Retrieved
July 21 , 2012 . Jump up ^ Hilton , Perez ( June 24 , 2010 ) . `` Chyler Leigh Describes Filming Deets Behind Grey 's Anatomy Death ! '' . PerezHilton.com .
Retrieved July 21 , 2012 . Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) .
</item 17>

<item 18>
“Flight” is the May 17, 2012 season-eight finale of *Grey’s Anatomy*, written by Shonda Rhimes and directed by Rob Corn. After a plane crash, six doctors fight
to survive; Lexie Grey dies beneath wreckage as Mark Sloan comforts her, while Derek, Meredith, Cristina, Arizona, and others are injured. In Seattle, Owen
fires Teddy, Bailey gets engaged, and Jackson considers a job elsewhere. Filmed at Big Bear Lake, the episode marked Chy
</item 18>

<item 19>
Flight (Grey's Anatomy)
Mark Sloan ) 's . `` Flight '' earned Rhimes an NAACP Image Award nomination and it was also nominated under several categories of Entertainment Weekly 's
finale awards . Upon its initial airing , the episode was viewed in the United States by 11.44 million people , garnered a 4.1 / 11 Nielsen rating / share in
the 18 -- 49 demographic , ranking fourth for the night in terms of viewership , and registering as Thursday 's highest - rated drama . Contents ( hide ) 1 Plot
2 Production 3 Reception 4 References 5 External links Plot ( edit ) After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie
Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan
( Eric Dane ) desperately fight to stay alive .
</item 19>

<item 20>
Flight (Grey's Anatomy)
Lexie 's death devastates Meredith , who is still desperately trying to find her husband . Eventually , she and Shepherd reunite and they fix his hand as best
as they can . Meanwhile , back at Seattle Grace Mercy West Hospital , no one is aware of what has happened to the other doctors . Dr. Richard Webber ( James
Pickens , Jr . ) prepares the annual dinner for the departing residents , which Dr. Alex Karev ( Justin Chambers ) , Dr. Jackson Avery ( Jesse Williams ) , and
Dr. April Kepner ( Sarah Drew ) are dreading . Avery makes the choice to take a job offer at Tulane Medical Center , and he and Kepner share a moment . Dr. Ben
Warren ( Jason George ) and Dr. Miranda Bailey ( Chandra Wilson ) decide to get married , even though Warren is going to start his surgical internship in Los
Angeles . After realizing Dr. Teddy Altman ( Kim Raver ) was offered a chief position at United States Army Medical Command ( MEDCOM ) and is refusing to leave
Seattle out of loyalty , Dr.
</item 20>
=== END ITEM id=4935a6e3a086d7fb ===

=== ITEM id=527c89b6814af4f9 ===
Gold sentences and facts:
Sentence 0: Life of Pi is a Canadian fantasy adventure novel by Yann Martel published in 2001 . The protagonist is Piscine Molitor `` Pi '' Patel , an Indian boy from Pondicherry who explores issues of spirituality and practicality from an early age . He survives 227 days after a shipwreck while stranded on a lifeboat in the Pacific Ocean with a Bengal tiger named Richard Parker .
  Fact 0.0: Life of Pi is a Canadian fantasy adventure novel.
  Fact 0.1: Life of Pi is a novel by Yann Martel.
  Fact 0.2: Life of Pi was published in 2001.
  Fact 0.3: The protagonist of Life of Pi is Piscine Molitor 'Pi' Patel.
  Fact 0.4: Piscine Molitor 'Pi' Patel is an Indian boy from Pondicherry.
  Fact 0.5: Piscine Molitor 'Pi' Patel explores issues of spirituality and practicality from an early age.
  Fact 0.6: Pi survives 227 days after a shipwreck.
  Fact 0.7: Pi is stranded on a lifeboat in the Pacific Ocean.
  Fact 0.8: Pi is stranded on the lifeboat with a Bengal tiger named Richard Parker.

Retrieved items:
<item 1>
Life of Pi
His father owns a zoo in Pondicherry . The livelihood provides the family with a relatively affluent lifestyle and some understanding of animal psychology . The
narrator describes how he acquired his full name , Piscine Molitor Patel , as a tribute to the swimming pool in France . After hearing schoolmates tease him by
transforming the first name into `` Pissing '' , he establishes the short form of his name as `` Pi '' when he starts secondary school . The name , he says ,
pays tribute to the irrational number which is the ratio of the circumference of a circle to its diameter . In recounting his experiences , Pi describes several
other unusual situations involving proper names : two visitors to the zoo , one a devout Muslim , and the other a committed atheist , bear identical names ; and
a 450 - pound tiger at the zoo bears the name Richard Parker as the result of a clerical error , in which human and animal names were reversed . Pi is raised as
a Hindu who practices vegetarianism . At the age of fourteen , he investigates Christianity and Islam , and decides to become an adherent of all three religions
, much to his parents ' dismay , saying he `` just wants to love God . ''
</item 1>

<item 2>
Life of Pi
A recurring theme throughout the novel seems to be believability . Pi at the end of the book asks the two investigators `` If you stumble at mere believability
, what are you living for ? '' According to Gordon Houser there are two main themes of the book : `` that all life is interdependent , and that we live and
breathe via belief . '' Growth through adversity ( edit ) PBS has described Martel 's story as one of `` personal growth through adversity . '' The main
character learns that `` tigers are dangerous '' at a young age when his father forces him to watch the zoo 's Royal Bengal tiger patriarch , Mahisha , devour a
live goat . Later , after he has been reduced to eking out a desperate existence on the lifeboat with the company of a fully grown tiger , Pi develops `` alpha
'' qualities as he musters the strength , will and skills he needs to survive . Inspiration ( edit ) In a 2002 interview with PBS , Martel said `` I was sort of
looking for a story , not only with a small ' s ' but sort of with a capital ' S ' -- something that would direct my life . ''
</item 2>

<item 3>
Life of Pi
Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena . Frightened , Pi constructs a small raft out of rescue flotation devices ,
tethers it to the bow of the boat and makes it his place of retirement . He begins conditioning Richard Parker to take a submissive role by using food as a
positive reinforcer , and seasickness as a punishment mechanism , while using a whistle for signals . Soon , Pi asserts himself as the alpha animal , and is
eventually able to share the boat with his feline companion , admitting in the end that Richard Parker is the one who helped him survive his ordeal . Pi
recounts various events while adrift in the Pacific Ocean . At his lowest point , exposure renders him blind and unable to catch fish . In a state of delirium ,
he talks with a marine `` echo '' , which he initially identifies as Richard Parker having gained the ability to speak , but it turns out to be another blind
castaway , a Frenchman , who boards the lifeboat with the intention of killing and eating Pi , but is eventually killed by Richard Parker .
</item 3>

<item 4>
Life of Pi
He was named after a swimming pool in Paris , despite the fact that neither his mother nor his father particularly liked swimming . The story is told as a
narrative from the perspective of a middle - aged Pi , now married with his own family , and living in Canada . At the time of main events of the story , he is
sixteen years old . He recounts the story of his life and his 227 - day journey on a lifeboat when his ship sinks in the middle of the Pacific Ocean during a
voyage to North America . Richard Parker ( edit ) A Bengal tiger Richard Parker is a royal Bengal tiger who is stranded on the lifeboat with Pi when the ship
sinks . Richard Parker lives on the lifeboat with Pi and is kept alive with the food and water Pi delivers . Richard Parker develops a relationship with Pi that
allows them to coexist in their struggle . In the novel , a hunter named Richard Parker is hired to kill a panther thought to have killed seven people within
two months . Instead , he accidentally immobilizes a female Bengal tiger with tranquilizer darts while her cub escapes hiding in a bush . Parker names the cub
Thirsty after his enthusiasm when drinking from a nearby river .
</item 4>

<item 5>
Life of Pi
Parker names the cub Thirsty after his enthusiasm when drinking from a nearby river . The paperwork that accompanies the shipment of the two tigers to Pi 's
family 's zoo in Pondicherry states that the cub 's name is `` Richard Parker '' and the hunter 's given name is `` Thirsty '' and his surname is `` None Given
'' , due to a mix - up with the names . Pi 's father finds the story so amusing that they continue to call the tiger `` Richard Parker '' . Reception ( edit )
Brian Bethune of Maclean 's describes Life of Pi as a `` head - scratching combination of dense religious allegory , zoological lore and enthralling adventure
tale , written with warmth and grace '' . Master Plots suggested that the `` central themes of Life of Pi concern religion and human faith in God '' . Reutter
said , `` So believable is Pi 's story telling that readers will be amazed . '' Gregory Stephens added that it `` achieves something more quietly spectacular .
'' Smith stated that there was `` no bamboozlement here . ''
</item 5>

<item 6>
Life of Pi
He tries to understand God through the lens of each religion , and comes to recognize benefits in each one . A few years later in 1977 , during the period when
Indian Prime Minister Indira Gandhi declares `` The Emergency '' , Pi 's father decides to sell the zoo and immigrate with his wife and sons to Canada . Part
two ( edit ) The second part of the novel begins with Pi 's family aboard the Tsimtsum , a Japanese freighter that is transporting animals from their zoo to
North America . A few days out of port from Manila , the ship encounters a storm and sinks . Pi manages to escape in a small lifeboat , only to learn that the
boat also holds a spotted hyena , an injured Grant 's zebra , and an orangutan named Orange Juice . Much to the boy 's distress , the hyena kills the zebra and
then Orange Juice . A tiger has been hiding under the boat 's tarpaulin : it 's Richard Parker , who had boarded the lifeboat with ambivalent assistance from Pi
himself some time before the hyena attack . Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena .
</item 6>

<item 7>
Life of Pi
The cook amputates the sailor 's leg for use as fishing bait , then kills the sailor himself as well as Pi 's mother for food , and soon he is killed by Pi ,
who dines on him . The investigators note parallels between the two stories . They soon conclude that the hyena symbolizes the cook , the zebra the sailor , the
orangutan Pi 's mother , and the tiger represents Pi . Pi points out that neither story can be proven and neither explains the cause of the shipwreck , so he
asks the officials which story they prefer : the one without animals or the one with animals . They eventually choose the story with the animals . Pi thanks
them and says : `` And so it goes with God . '' The investigators then leave and file a report . Major themes ( edit ) Life is a story ( edit ) Life of Pi ,
according to Yann Martel , can be summarized in three statements : `` Life is a story ... You can choose your story ... A story with God is the better story .
'' A recurring theme throughout the novel seems to be believability .
</item 7>

<item 8>
Life of Pi
He spoke of being lonely and needing direction in his life , and found that writing the novel met this need . Richard Parker and shipwreck narratives ( edit )
The name of Martel 's tiger , Richard Parker , was inspired by a character in Edgar Allan Poe 's nautical adventure novel The Narrative of Arthur Gordon Pym of
Nantucket ( 1838 ) . In this book , Richard Parker is a mutineer who is stranded and eventually cannibalized on the hull of an overturned ship ( and there is a
dog aboard who is named Tiger ) . The author also had in mind another occurrence of the name , in the famous legal case R v Dudley and Stephens ( 1884 ) where a
shipwreck again results in the cannibalism of a cabin boy named Richard Parker , this time in a lifeboat . A third Richard Parker drowned in the sinking of the
Francis Spaight in 1846 , described by author Jack London , and later the cabin boy ( not Richard Parker ) was cannibalized . Having read about these events ,
Yann Martel thought , `` So many victimized Richard Parkers had to mean something . ''
</item 8>

<item 9>
Life of Pi
Some time later , Pi 's boat comes ashore on a floating island network of algae and inhabited by hundreds of thousands of meerkats . Soon , Pi and Richard
Parker regain strength , but the boy 's discovery of the carnivorous nature of the island 's plant life forces him to return to the ocean . Two hundred and
twenty - seven days after the ship 's sinking , the lifeboat washes onto a beach in Mexico , after which Richard Parker disappears into the nearby jungle
without looking back , leaving Pi heartbroken at the abrupt farewell . Part three ( edit ) The third part of the novel describes a conversation between Pi and
two officials from the Japanese Ministry of Transport , who are conducting an inquiry into the shipwreck . They meet him at the hospital in Mexico where he is
recovering . Pi tells them his tale , but the officials reject it as unbelievable . Pi then offers them a second story in which he is adrift on a lifeboat not
with zoo animals , but with the ship 's cook , a Taiwanese sailor with a broken leg , and his own mother .
</item 9>

<item 10>
Life of Pi
Canongate Books . 14 May 2002 . Archived from the original on 18 March 2008 . Retrieved 1 September 2010 . Jump up ^ Martel , Yann . `` How Richard Parker Came
to Get His Name '' . Amazon.com . Retrieved 1 September 2010 . Jump up ^ `` From the Author -- Yann Martel -- Powell 's Books '' . Powells.com . Archived from
the original on 14 January 2013 . Retrieved 30 December 2012 . Jump up ^ Mitgang , Herbert ( 11 July 1990 ) . `` Books of The Times ; Fleeing the Nazis With a
Jaguar That May Be Real '' . The New York Times . Retrieved 2 September 2010 . Jump up ^ Rohter , Larry ( 11 July 1990 ) . `` Tiger in a Lifeboat , Panther in a
Lifeboat : A Furor Over a Novel '' . The New York Times . Retrieved 2 September 2010 .
</item 10>
=== END ITEM id=527c89b6814af4f9 ===
