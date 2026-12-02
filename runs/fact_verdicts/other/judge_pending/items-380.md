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

=== ITEM id=f45ee498c294a6e9 ===
Gold sentences and facts:
Sentence 0:  It has an area of 1208 km2 and had a population of 600,000 in 2003.
  Fact 0.0: Ezhou has an area of 1208 km2.
  Fact 0.1: Ezhou had a population of 600,000 in 2003.
Sentence 1: Ezhou () is a prefecture-level city in eastern Hubei Province, China.
  Fact 1.0: Ezhou is a prefecture-level city.
  Fact 1.1: Ezhou is in eastern Hubei Province.
  Fact 1.2: Ezhou is in China.
Sentence 2:  As of the 2010 census, the city had a population of 1,048,668, of which 668,727 lived in the core Echeng District.
  Fact 2.0: As of the 2010 census, Ezhou had a population of 1,048,668.
  Fact 2.1: As of the 2010 census, 668,727 of Ezhou's residents lived in the core Echeng District.
Sentence 3:  The Ezhou - Huanggang built-up ("or metro") area was home to 1,035,496 inhabitants from the Echeng and Huangzhou, Huanggang Districts.
  Fact 3.0: The Ezhou-Huanggang built-up (or metro) area was home to 1,035,496 inhabitants.
  Fact 3.1: The inhabitants of the Ezhou-Huanggang built-up area came from the Echeng and Huangzhou districts of Huanggang.

Retrieved items:
<item 1>
Du Zheheng
Du Zheheng () (1910–1975) was a People's Republic of China politician.

 He was born in Kaiyuan, Liaoning.

 In 1936, after attending Northeastern University, he went to Xi'an to participate in the Xi'an Incident.

 In 1937, he joined the Communist Party of China.

 During the Second Sino-Japanese War, he was a member of the Eighth Route Army, active in Hebei, Shanxi, Shandong and Henan Provinces.

 He was Secretary of Liaobei Province and vice-chairman of Liaodong (also called Andong Province).

 In 1950, he joined the People's Volunteer Army in the Korean War.

 Upon his return to China, he was agricultural minister for the Northeast Greater Administrative Area.

 In 1954, upon the dissolution of the greater administrative areas, he was made the 1st governor of his home province.
</item 1>

<item 2>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 2>

<item 3>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 3>

<item 4>
Ludhiana
Ludhiana is a city and a municipal corporation in Ludhiana district in the Indian state of Punjab, and is the largest city north of Delhi.

 It is the largest city in the state, with an area of 310sq.

 km and an estimated population of 1,789,650 as of the 2015.

 The population increases substantially during the harvesting season due to the migration of labourers from the eastern states of Uttar Pradesh, Bihar, Odisha.

 The city stands on the Sutlej River's old bank, 13 km south of its present course.

 It is an industrial centre of northern India, and was referred to as India's Manchester by the BBC.
</item 4>

<item 5>
Dafeng District
Dafeng () is a coastal district under the administration of Yancheng, Jiangsu province, China.

 Located on the Jiangsu North Plain with a coastline of 112 km , Dafeng was historically one of the largest salt-making areas in China and now is famed for its
well preserved eco-system and numerous national conservation parks.

 The district has the largest national nature reserve for a rare deer species, Père David's Deer or Milu (麋鹿 ) in Chinese.

 It borders the prefecture-level city of Taizhou to the southwest.
</item 5>

<item 6>
Ezhou
Ezhou () is a prefecture-level city in eastern Hubei Province, China.

 As of the 2010 census, the city had a population of 1,048,668, of which 668,727 lived in the core Echeng District.

 The Ezhou - Huanggang built-up ("or metro") area was home to 1,035,496 inhabitants from the Echeng and Huangzhou, Huanggang Districts.
</item 6>

<item 7>
Jiangyin dialect
Jiangyin dialect (江阴话) is a Northern Wu Chinese dialect spoken in the city of Jiangyin in Jiangsu province.

 Jiangyin dialect is a member of the Wu Chinese Taihu Wu family of dialects, which means the inhabitants speak a dialect similar to that of nearby Wuxi,
Changzhou, Suzhou, and Shanghai.

 Jiangyin dialect itself is of the Piling variety, related to the Changzhou dialect.

 Jiangyin dialect has the highest degree of mutual intelligibility with the dialects of the closest neighboring cities of Changzhou and Wuxi but also has a
fairly large degree of mutual intelligibility with the dialects of nearby Suzhou and Shanghai.

 As one travels south towards Wuxi away from the urban center of Jiangyin, Jiangyin dialect gradually becomes more and more closer sounding to the Wuxi dialect.
</item 7>

<item 8>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 8>

<item 9>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 9>

<item 10>
Suining
Suining (; Sichuanese Pinyin: Xunin; Sichuanese pronunciation: ; ) is a prefecture-level city of eastern Sichuan province in Southwest China.

 In 2002, Suining had a population of 658,798.
</item 10>

<item 11>
Jiangxia Tidal Power Station
The Jiangxia Tidal Power Station (江厦潮汐电站) is the fourth largest tidal power station in the world, located in Wuyantou, Wenling City, Zhejiang Province, China.

 Although the proposed design for the facility was 3,000 kW, the current installed capacity is 3,200 kW, generated from one unit of 500 kW, one unit of 600 kW,
and three units of 700 kW, totalling the installed capacity to 3,200 kW.

 Proposals were made to install a sixth 700 kW unit, but this has not yet been installed.

 The facility generates up to 6.5 GWh of power annually.
</item 11>

<item 12>
Dujiangyan City
Dujiangyan () is a county-level city, a subdivision of Chengdu, the capital of Sichuan Province, People's Republic of China.

 Its north-west region forms a border with sourthern Ngawa Tibetan and Qiang Autonomous Prefecture.

 It has an area of 1208 km2 and had a population of 600,000 in 2003.
</item 12>

<item 13>
Huan River
The Huan River (), or Anyang River (安阳河), is a river in Henan, China, and part of the Hai River basin.

 The river rises north of Linzhou in northwestern Henan, and joins the Wei River near Neihuang in the northeast of the province.
</item 13>

<item 14>
Hulunbuir
Hulunbuir or Hulun Buir (Mongolian: ; , "Hūlúnbèi'ěr") is a region that is governed as a prefecture-level city in northeastern Inner Mongolia, in China.

 Its administrative center is located at Hailar District, its largest urban area.

 Major scenic features are the high steppes of the Hulun Buir grasslands, the Hulun and Buir lakes (the latter partially in Mongolia), and the Khingan range.

 Hulun Buir borders Russia to the north and west, Mongolia to the south and west, Heilongjiang province to the east and Hinggan League to the direct south.

 Hulunbuir is a linguistically diverse area: next to Mandarin Chinese, Mongolian dialects such as Khorchin and Buryat, the Mongolic language Dagur and some
Tungusic languages are spoken there.
</item 14>

<item 15>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 15>

<item 16>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 16>

<item 17>
Yandang Mountains
Yandang Mountains or Yandangshan (Chinese:  雁蕩山 ,  雁荡山 ,  "Yàndàng Shān",  "Wild Goose Pond Mountain(s)") refers, in the broad sense, to a coastal mountain
range in southeastern Zhejiang province in eastern China, covering much of the prefecture-level city of Wenzhou (from Pingyang County in the south to Yueqing
County in the northeast) and extending to the county-level city of Wenling in Taizhou prefecture.

 The mountain range is divided in two by the Oujiang River, the two parts being the North Yandang and South Yandang.

 More narrowly, Yandangshan is also used more narrowly to refer to Mount Yandang , a specific part of the North Yandang around an ancient caldera near a small
town of the same name (雁荡镇 , "Yàndàng Zhèn").

 The highest peaks of North Yandang are located here, and this is also the main tourist spot.
</item 17>

<item 18>
List of Kerala cities by population
The article lists major cities in Kerala based on the total population in city corporations or municipalities and their outgrowths.

 This list is based on the latest census data.

 Population of cities after major mergers post to latest census are also included.
</item 18>

<item 19>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 19>

<item 20>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 20>
=== END ITEM id=f45ee498c294a6e9 ===

=== ITEM id=237f87ef7b7db171 ===
Gold sentences and facts:
Sentence 0: The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly .
  Fact 0.0: The Roosevelt Corollary was an addition to the Monroe Doctrine.
  Fact 0.1: President Theodore Roosevelt articulated the Roosevelt Corollary.
  Fact 0.2: Theodore Roosevelt articulated the Roosevelt Corollary in his State of the Union address in 1904.
  Fact 0.3: The Roosevelt Corollary was articulated after the Venezuela Crisis of 1902-03.
  Fact 0.4: The Roosevelt Corollary states that the United States will intervene in conflicts between European countries and Latin American countries.
  Fact 0.5: Under the Roosevelt Corollary, the United States intervenes to enforce legitimate claims of the European powers.
  Fact 0.6: Under the Roosevelt Corollary, the United States intervenes rather than having the Europeans press their claims directly.

Retrieved items:
<item 1>
The list traces settlements across the Americas from prehistoric Tlapacoya (7500 BC), Puerto Hormiga (4000 BC), and Caral (2627 BC) through 1732. It includes
Indigenous cities and pueblos, Norse L’Anse aux Meadows (1001), and European-founded settlements, especially Spanish colonial cities established from 1492
onward. Entries span present-day Latin America, the Caribbean, Canada, the United States, and Greenland, noting distinctions such as
</item 1>

<item 2>
American entry into World War I
This sentiment played a major role in arousing fear of Germany , and suspicions regarding everyone of German descent who could not `` prove '' 100 % loyalty .
Preparedness movement ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template message ) Main article :
Preparedness Movement By 1915 , Americans were paying much more attention to the war . The sinking of the Lusitania had a strong effect on public opinion
because of the deaths of American civilians . That year , a strong `` Preparedness '' movement emerged . Proponents argued that the United States needed to
immediately build up strong naval and land forces for defensive purposes ; an unspoken assumption was that America would fight sooner or later .
</item 2>

<item 3>
Roosevelt Corollary
Econ Journal Watch , 4 ( 1 ) , 3 - 45 . Glickman , Robert Jay . Norteamérica vis - à - vis Hispanoamérica : ¿ opposición o asociación ? Toronto : Canadian
Academy of the Arts , 2005 . ISBN 0 - 921907 - 09 - 5 . Meiertöns , Heiko ( 2010 ) The Doctrines of US Security Policy - An Evaluation under International Law ,
Cambridge University Press , ISBN 978 - 0 - 521 - 76648 - 7 . Mitchell , Nancy . The Danger of Dreams : German and American Imperialism in Latin America ( 1999
) , Mitchener , Kris James , and Marc Weidenmier . `` Empire , public goods , and the Roosevelt Corollary . '' Journal of Economic History ( 2005 ) 64 # 5 pp
658 + Rabe , Stephen G. `` Theodore Roosevelt , the Panama Canal and the Roosevelt Corollary : Sphere of Influence Diplomacy , '' ch 16 in Serge Ricard , ed.
</item 3>

<item 4>
Roosevelt’s Corollary redefined the Monroe Doctrine and helped justify repeated U.S. military interventions in Latin America over the next 15–20 years. Marines
became known as “State Department troops” for protecting U.S. interests, deepening confrontation and imperialism in the Caribbean and Central America. In 1904,
the United States intervened in debt-ridden Dominican Republic, taking control of customs revenue to repay foreign creditors. This use of U.S. advisers and
temporary protectorates to stabilize
</item 4>

<item 5>
The Roosevelt Corollary expanded the Monroe Doctrine: while barring European involvement in Latin America, it claimed the United States could intervene
militarily there as a “police power” to keep Europeans out. Critics view it as an imperialist justification for U.S. intervention and corporate advantage; it
was cited to justify Operation PBSUCCESS, which ousted Guatemala’s elected president Jacobo Árbenz and installed Carlos Castillo Armas. Other critics argue such
policies harm national security and domestic politics.
</item 5>

<item 6>
Roosevelt Corollary
The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the
Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries
to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly . Roosevelt tied his policy to the Monroe
Doctrine , and it was also consistent with his foreign policy included in his Big Stick Diplomacy . Roosevelt stated that in keeping with the Monroe Doctrine ,
the United States was justified in exercising `` international police power '' to put an end to chronic unrest or wrongdoing in the Western Hemisphere . While
the Monroe Doctrine had sought to prevent European intervention , the Roosevelt Corollary was used to justify US intervention throughout the hemisphere . In
1934 , President Franklin D. Roosevelt renounced interventionism and established his Good Neighbor policy for the Western Hemisphere .
</item 6>

<item 7>
The 1904 Roosevelt Corollary expanded the Monroe Doctrine, claiming the U.S. could act as a regional “police power” to prevent European intervention, enforce
debts, and address instability. Applied in the Dominican Republic, it helped justify occupations and interventions across Latin America and was criticized as
imperialist. The Clark Memorandum, Hoover’s policies, and Franklin Roosevelt’s 1934 Good Neighbor policy marked retreats, though Cold War priorities revived
interventionism. The fragmented material also includes bibliographies
</item 7>

<item 8>
American moralists believed the United States should avoid reactionary empires and preserve democratic ideals, trusting the world would eventually embrace them.
In 1917, they feared democracy’s defeat. Religious leaders, women led by Jane Addams, William Jennings Bryan, and especially President Woodrow Wilson supported
moralism. Wilson won their backing by calling for a “war to make the world safe for democracy,” and Americans overwhelmingly agreed to fight for their ideals.
</item 8>

<item 9>
The United States demanded respect for neutral ships and condemned civilian deaths at sea. Britain seized American vessels, but backed down after Wilson
protested; his adviser Edward M. House said Britain had violated neutral rights extensively, though courteously. German submarines sank ships without warning,
arguing that surfacing was dangerous because British merchant ships were armed and too small to rescue submarine crews. The U.S. warned Germany in February 1915
about submarine warfare; on April 22, the German Embassy issued a warning to Americans
</item 9>

<item 10>
American entry into World War I
To make the conflict seem like a better idea , he painted the conflict idealistically , stating that the war would `` make the world safe for democracy '' and
later that it would be a `` war to end war '' . The United States had a moral responsibility to enter the war , Wilson proclaimed . The future of the world was
being determined on the battlefield , and American national interest demanded a voice . Wilson 's definition of the situation won wide acclaim , and , indeed ,
has shaped America 's role in world and military affairs ever since . Wilson believed that if the Central Powers won , the consequences would be bad for the
United States . Germany would have dominated the continent and perhaps would gain control of the seas as well . Latin America could well have fallen under
Berlin 's control . The dream of spreading democracy , liberalism , and independence would have been shattered . On the other hand , if the Allies had won
without help , there was a danger they would carve up the world without regard to American commercial interests . They were already planning to use government
subsidies , tariff walls , and controlled markets to counter the competition posed by American businessmen .
</item 10>

<item 11>
Roosevelt Corollary
Contents ( hide ) 1 Use 1.1 Shift to the `` Good Neighbor '' policy 2 Criticism 3 See also 4 References 5 Bibliography Use ( edit ) See also : Overseas
interventions of the United States The Roosevelt Corollary was an addition to the Monroe Doctrine ; however , it could be seen as a departure . While the Monroe
Doctrine said European countries should stay out of Latin America , the Roosevelt Corollary took this further to say he had the right to exercise military force
in Latin American countries to keep European countries out . Historian Walter LaFeber wrote ( Roosevelt ) essentially turns the Monroe Doctrine on its head and
toes says the Europeans should stay out , but the United States has the right , under the doctrine , to go in to exercise police power to keep the Europeans out
of the way .
</item 11>

<item 12>
On April 22, 1915, Germany warned Americans not to travel on ships bound for Britain. Two weeks later, a German submarine sank the British passenger liner
*Lusitania*, killing 1,198 people, including 128 Americans. The attack and reports of atrocities in Belgium turned U.S. opinion against Germany, though not yet
in favor of war. President Wilson warned Germany of “strict accountability,” and Berlin temporarily ordered submarines to avoid passenger ships. In January
1917,
</item 12>

<item 13>
Roosevelt Corollary
Serge Ricard of the University of Paris goes even further , stating that the Roosevelt Corollary was not merely an addendum to the earlier Monroe Doctrine ,
through which the U.S. pledged to protect the Americas from European imperialist interventions . Rather , the Roosevelt Corollary was `` an entirely new
diplomatic tenet that epitomized his ' big stick ' approach to foreign policy . '' In other words , while the Monroe Doctrine sought to bar entry to the
European empires , the Roosevelt Corollary announced the United States intention to take their place . See also ( edit ) International relations portal
Government of the United States portal United States portal Wikisource has original text related to this article : Roosevelt Corollary History of the United
States ( 1865 -- 1918 ) United States territorial acquisitions New Imperialism Dollar Diplomacy Big Stick ideology Drago Doctrine Bush Doctrine References (
edit ) Jump up ^ Theodore Roosevelt , 26th President . Prod . David Grubin . By David Grubin and Geoffrey C. Ward . Perf . Walter LaFeber . David Grubin
Productions , Inc. , 1996 .
</item 13>

<item 14>
As World War I drew attention in 1915, the Lusitania’s sinking and deaths of Americans strengthened calls for military preparedness. Anglophile northeastern
leaders, including Theodore Roosevelt, Leonard Wood, Henry Cabot Lodge, and Elihu Root, urged stronger forces and closer ties with Britain, anticipating
eventual war. Many opposed war, including Secretary of State William Jennings Bryan, who resigned over Wilson’s increasingly bellicose stance. German and Irish
communities were prominent among grassroots opponents; anti-G
</item 14>

<item 15>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 15>

<item 16>
Serge Ricard argues that the Roosevelt Corollary was not simply an extension of the Monroe Doctrine, which opposed European intervention in the Americas.
Instead, it established a new diplomatic principle reflecting Theodore Roosevelt’s “big stick” policy: the United States would assume the interventionist role
previously held by European powers. Related topics include Dollar Diplomacy, the Drago Doctrine, and U.S. imperial expansion.
</item 16>

<item 17>
Wilson portrayed U.S. entry into World War I as a moral duty to make the world safe for democracy and end future wars, arguing that America’s interests and the
world’s future were at stake. A Central Powers victory could bring German dominance over Europe, the seas, and possibly Latin America, crushing democratic
ideals. An Allied victory without U.S. involvement might threaten American commerce through protected markets and trade barriers. Wilson’s argument won broad
support and helped shape America’s later global role.
</item 17>

<item 18>
American entry into World War I
Congressman James Hay , Democrat of Virginia was the powerful chairman of the House Committee on Military Affairs . He repeatedly blocked prewar efforts to
modernize and enlarge the army . Preparedness was not needed because Americans were already safe , he insisted in January 1915 : Isolated as we are , safe in
our vastness , protected by a great navy , and possessed of an army sufficient for any emergency that may arise , we may disregard the lamentations and
predictions of the militarists . German Americans ( edit ) German Americans by this time usually had only weak ties to Germany ; however , they were fearful of
negative treatment they might receive if the United States entered the war ( such mistreatment was already happening to German - descent citizens in Canada and
Australia ) . Almost none called for intervening on Germany 's side , instead calling for neutrality and speaking of the superiority of German culture . As more
nations were drawn into the conflict , however , the English - languages press increasingly supporting Britain , while the German - American media called for
neutrality while also defending Germany 's position . Chicago 's Germans worked to secure a complete embargo on all arms shipments to Europe .
</item 18>

<item 19>
Cuban War of Independence
Joseph E. Wisan wrote in an essay titled `` The Cuban Crisis As Reflected In The New York Press '' , published in `` American Imperialism '' in 1898 : `` In the
opinion of the writer , the Spanish -- American War would not have occurred had not the appearance of Hearst in New York journalism precipitated a bitter battle
for newspaper circulation . '' It has also been argued that the main reason the United States entered the war was its failed attempt to purchase Cuba from Spain
. Further information : Propaganda of the Spanish -- American War Hostilities started hours after the declaration of war when a contingent of US Navy ships
under Admiral William T. Sampson blockaded several Cuban ports . The Americans decided to invade Cuba and to start in Oriente , where the Cubans had almost
absolute control . They cooperated by establishing a beachhead and protecting the U.S. landing in Daiquiri . The first U.S. objective was to capture the city of
Santiago de Cuba in order to destroy Linares ' army and Cervera 's fleet .
</item 19>

<item 20>
The 1904 Roosevelt Corollary expanded the Monroe Doctrine after the 1902–03 Venezuela Crisis. Theodore Roosevelt claimed the United States could act as an
“international police power,” intervening in Latin American conflicts to enforce European claims and prevent chronic unrest—justifying U.S. intervention across
the hemisphere. In 1934, Franklin D. Roosevelt renounced interventionism in favor of the Good Neighbor policy.
</item 20>
=== END ITEM id=237f87ef7b7db171 ===

=== ITEM id=c5b538f74dda874f ===
Gold sentences and facts:
Sentence 0: The Washington City Canal operated from 1815 until the mid-1850s in Washington, D.C. The canal connected the Anacostia River, called the "Eastern Branch" at that time, to Tiber Creek, the Potomac River, and later the Chesapeake and Ohio Canal (C&O).
  Fact 0.0: The Washington City Canal operated from 1815 until the mid-1850s.
  Fact 0.1: The Washington City Canal operated in Washington, D.C.
  Fact 0.2: The Washington City Canal connected the Anacostia River to Tiber Creek.
  Fact 0.3: The Washington City Canal connected the Anacostia River to the Potomac River.
  Fact 0.4: The Washington City Canal later connected the Anacostia River to the Chesapeake and Ohio Canal (C&O).
  Fact 0.5: The Anacostia River was called the 'Eastern Branch' at that time.
Sentence 1: The Whitewater Canal, which was built between 1836 and 1847, spanned a distance of seventy-six miles and stretched from Lawrenceburg, Indiana on the Ohio River to Hagerstown, Indiana.
  Fact 1.0: The Whitewater Canal was built between 1836 and 1847.
  Fact 1.1: The Whitewater Canal spanned a distance of seventy-six miles.
  Fact 1.2: The Whitewater Canal stretched from Lawrenceburg, Indiana.
  Fact 1.3: Lawrenceburg, Indiana is on the Ohio River.
  Fact 1.4: The Whitewater Canal stretched to Hagerstown, Indiana.

Retrieved items:
<item 1>
Cayuga–Seneca Canal
The Cayuga–Seneca Canal is a canal in New York, United States.

 It is now part of the New York State Canal System.
</item 1>

<item 2>
Lowell Power Canal System and Pawtucket Gatehouse
The Lowell Power Canal System is the largest power canal system in the United States, at 5.6 miles in length.

 The system's estimated output is 10,000 horsepower, operating six major canals on two levels, controlled by numerous gates.

 The system was begun in the 1790s, beginning its life as a transportation canal called the Pawtucket Canal, which was constructed to get logs from New
Hampshire down the Merrimack River to shipbuilding centers at Newburyport, Massachusetts, bypassing the 30-plus-foot drop of the Pawtucket Falls.
</item 2>

<item 3>
Brunswick–Altamaha canal
The Brunswick–Altamaha Canal was a 12-mile-long canal built to connect the Altamaha River to the city of Brunswick, Georgia at the Turtle River to transport
goods from Brunswick's port to areas farther north and inland.

 It included locks on both ends of the canal.

 The canal was originally proposed in 1798 and after two failed charters (1826 and 1830), construction was started in 1836 by Thomas Butler King.

 The project was estimated to cost $450,000.

 The canal was finished and opened in 1854; however, by that time the canal was obsolete because of new railroads.

 The canal was closed by 1860.

 The Columbian mammoth was discovered during the construction of the canal.
</item 3>

<item 4>
Cincinnati and Whitewater Canal Tunnel
The Cincinnati and Whitewater Canal Tunnel is a historic yet abandoned canal tunnel in the southwestern corner of the U.S. state of Ohio.

 Located within the village of Cleves near Cincinnati, it was constructed in 1837 as part of the Whitewater Canal system.

 Since the canal's closure, it has largely been forgotten, but it has been designated a historic site.
</item 4>

<item 5>
Pennsylvania Canal (Delaware Division)
The Delaware Division of the Pennsylvania Canal, more commonly called the Delaware Canal, runs for 60 mi parallel to the right bank of the Delaware River from
the entry locks near the mouth of the Lehigh River and terminal end of the Lehigh Canal at Easton south to Bristol.

 At Easton, which today is the home of The National Canal Museum, the Delaware Canal also connected with the Morris Canal built to carry anthracite coal to
energy starved New Jersey industries.

 Later, with a crossing-lock constructed at New Hope, the New Hope 'outlet lock' (1847) connected by Cable Ferry to a feeder navigation/canal at Bull's Island
along the opposite shore from Lumberville, which ran over 22 mi south along the left bank through Trenton to Bordentown, the west end of the Delaware and
Raritan Canal (1834) to New York City via New Brunswick.

 as part of the solution to the United States' first energy crisis.
</item 5>

<item 6>
Edison Sault Power Canal
The Edison Sault Power Canal supplies the Saint Marys Falls Hydropower Plant, a Cloverland Electric Cooperative hydroelectric plant, in Sault Ste. Marie,
Michigan.

 Excavation of the power canal began in September 1898 and was completed in June 1902.

 The canal and hydroelectric complex were named a Historic Civil Engineering Landmark in 1983.
</item 6>

<item 7>
Susquehanna and Tidewater Canal
A copy of a detailed survey blueprint of the entire canal system including structures and property ownership details was donated (date unknown) by the Safe
Harbor Water Power Corporation to Millersville University (assessed on 10/06/2016 in the MU Archives at Sp.

 Coll.

 Map 386.409748 S128 Folio).

 The survey consists of 67 pages, 98 x 30 cm.

 and is undated but the assumption is the original was created while the canal was in use.
</item 7>

<item 8>
New York State Canal System
The New York State Canal System (formerly known as the New York State Barge Canal) is a successor to the Erie Canal and other canals within New York.

 Currently, the 525 mi system is composed of the Erie Canal, the Oswego Canal, the Cayuga–Seneca Canal, and the Champlain Canal.

 In 2014 the system was listed as a national historic district on the National Register of Historic Places in its entirety, and in 2016 it was designated a
National Historic Landmark.
</item 8>

<item 9>
Susquehanna and Tidewater Canal
The Susquehanna and Tidewater Canal between Wrightsville, Pennsylvania, and Havre de Grace, Maryland, at the head of Chesapeake Bay, provided an interstate
shipping alternative to 19th-century arks, rafts, and boats plying the difficult waters of the lower Susquehanna River.

 Built between 1836 and 1840, it ran 43 mi along the west bank of the river and rendered obsolete an older, shorter canal along the east bank.

 Of its total length, 30 mi were in Pennsylvania and 13 mi in Maryland.

 Though rivalry between Philadelphia, Pennsylvania, and Baltimore, Maryland, delayed its construction, the finished canal brought increased shipments of coal
and other raw materials to both cities from Pennsylvania's interior.

 Competition from railroads was a large factor in the canal's decline after 1855.

 Canal remnants, including a lock keeper's house, have been preserved in Maryland, and locks 12 and 15 have been preserved in Pennsylvania.
</item 9>

<item 10>
Tiber Creek
Tiber Creek or Tyber Creek is a tributary of the Potomac River in Washington, D.C. In the 19th century it was modified to become part of the Washington City
Canal, and subsequently was enclosed in a tunnel.
</item 10>

<item 11>
Pennsylvania Canal (Delaware Division)
as part of the solution to the United States' first energy crisis.

 The Commonwealth of Pennsylvania built the Delaware canal to feed anthracite stone coal to energy-hungry Philadelphia as part of its transportation
infrastructure building plan known as the Main Line of Public Works—a legislative initiative creating a collection of self-reinforcing internal improvements to
commercial transportation capabilities.
</item 11>

<item 12>
Pennsylvania and Ohio Canal
The Pennsylvania and Ohio Canal, also known as the P & O Canal, the Cross Cut Canal and the Mahoning Canal was a shipping canal which operated from 1840 until
1877 (though the canal was completely abandoned by 1872).

 It was unique in that it served to connect canals in two states (the Ohio and Erie Canal in Ohio and the Beaver and Erie Canal in Pennsylvania) and was funded
by private interests.
</item 12>

<item 13>
Duck Creek Aqueduct
Duck Creek Aqueduct, also known as the Metamora Aqueduct and Whitewater Canal Aqueduct, is a historic aqueduct carrying the Whitewater Canal over Duck Creek in
Metamora Township, Franklin County, Indiana.

 It is the only surviving covered wood aqueduct in the United States as such it is a form of covered bridge.

 It is a single-span Burr through truss aqueduct and measures approximately 90 feet long, 25 feet wide, and 25 feet deep.

 The original aqueduct was built between 1839 and 1843.

 The present structure was built in 1846, after the original aqueduct was washed out in a flood.

 It was strengthened in 1868, and repaired in 1901.

 After abandonment and deterioration, the Duck Creek Aqueduct was restored to its present appearance in 1946-1949.
</item 13>

<item 14>
Dundee Canal
The Dundee Canal was an industrial canal in Clifton and Passaic in Passaic County, New Jersey.

 It was built between 1858 and 1861 and ran parallel to the Passaic River.

 It supplied hydropower and water for manufacturing.

 There was interest by some members of the business community to modify the canal to support navigational uses, but the canal was never used for that purpose.
</item 14>

<item 15>
Washington City Canal
The Washington City Canal operated from 1815 until the mid-1850s in Washington, D.C. The canal connected the Anacostia River, called the "Eastern Branch" at
that time, to Tiber Creek, the Potomac River, and later the Chesapeake and Ohio Canal (C&O).

 The canal fell into disuse in the late 19th century and the city government covered over or filled in various sections.
</item 15>

<item 16>
Dismal Swamp Canal
The Dismal Swamp Canal is located along the eastern edge of the Great Dismal Swamp in Virginia and North Carolina in the United States.

 It is the oldest continually operating man-made canal in the United States, opened in 1805, and closed in October 2016.

 It is part of the Intracoastal Waterway, an inland route, which parallels the east coast and offers boaters shelter from the Atlantic Ocean from Manasquan
Inlet, New Jersey, to Brownsville, Texas.

 The route runs through bays, lakes, rivers, streams, and canals, and includes the Intracoastal Waterway running from Norfolk, Virginia, to the Florida Keys.
</item 16>

<item 17>
Whitewater Canal
The Whitewater Canal, which was built between 1836 and 1847, spanned a distance of seventy-six miles and stretched from Lawrenceburg, Indiana on the Ohio River
to Hagerstown, Indiana.
</item 17>

<item 18>
Power canal
A Power Canal refers to a canal used for hydraulic power generation, rather than for transport of watercraft.

 The power canal was a major factor in the Industrial revolution in New England in the 19th century.

 Most early power canals were mill races used mechanically to transfer power directly from falling water to machinery in mill buildings.

 Later, the hydraulic power generated electricity locally for the same mill factories.

 These power canals were often filled in as electricity (transported by power lines) replaced the need for local water power, and road transport needs or city
expansion needs reclaimed the land.

 Some hydraulic power canals were transformed into local electric generators, but most were closed.

 Remains of power canals can be seen in old mill towns and are often protected as historical structures today.
</item 18>

<item 19>
Whitewater River (Great Miami River)
The Whitewater River is a 101 mi southerly flowing right tributary of the Great Miami River in southeastern Indiana and southwestern Ohio in the United States.

 It is formed by the confluence of two forks, the West Fork and East Fork.

 The name is a misnomer, as there is no true white water on the river.

 However, there are many rapids due to the steep gradient present - the river falls an average of 6 ft/mile .

 The gradient rendered upstream navigation impossible, and in the mid-nineteenth century resulted in the construction of the Whitewater Canal paralleling the
river from north of Connersville, Indiana, to the Ohio River.
</item 19>

<item 20>
Raritan Water Power Canal
The Raritan Water Power Canal in Raritan, New Jersey was a three-mile long water power canal built during the early 1840s to power industries.

 The canal has been determined to be eligible for the National Register.

 The canal is included in Duke Island Park, as part of the Somerset County Park System.
</item 20>
=== END ITEM id=c5b538f74dda874f ===

=== ITEM id=5e5c87dbe5330fb8 ===
Gold sentences and facts:
Sentence 0: The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al - Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world . With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9 mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River .
  Fact 0.0: The Dead Sea is also called יָם הַמֶּלַח (Yam ha-Melah) in Hebrew, which means Sea of Salt.
  Fact 0.1: The Dead Sea is also called البحر الميت (Al-Bahr al-Mayyit) in Arabic.
  Fact 0.2: The Dead Sea is a salt lake.
  Fact 0.3: The Dead Sea is bordered by Jordan to the east.
  Fact 0.4: The Dead Sea is bordered by Israel and Palestine to the west.
  Fact 0.5: The surface and shores of the Dead Sea are 430.5 metres (1,412 ft) below sea level.
  Fact 0.6: The surface and shores of the Dead Sea are Earth's lowest elevation on land.
  Fact 0.7: The Dead Sea is 304 m (997 ft) deep.
  Fact 0.8: The Dead Sea is the deepest hypersaline lake in the world.
  Fact 0.9: In 2011, the Dead Sea had a salinity of 342 g/kg, or 34.2%.
  Fact 0.10: The Dead Sea is 9.6 times as salty as the ocean.
  Fact 0.11: The Dead Sea is one of the world's saltiest bodies of water.
  Fact 0.12: The Dead Sea's salinity makes for a harsh environment in which plants and animals cannot flourish.
  Fact 0.13: The Dead Sea's name comes from its harsh environment in which plants and animals cannot flourish.
  Fact 0.14: The Dead Sea is 50 kilometres (31 mi) long.
  Fact 0.15: The Dead Sea is 15 kilometres (9 mi) wide at its widest point.
  Fact 0.16: The Dead Sea lies in the Jordan Rift Valley.
  Fact 0.17: The main tributary of the Dead Sea is the Jordan River.

Retrieved items:
<item 1>
Dead Sea
Encyclopedia of world geography . Facts on File . p. 237 . ISBN 9780816072293 . Jump up ^ `` Dead Sea - Composition of Dead Sea Water '' . Archived from the
original on 2013 - 11 - 04 . ^ Jump up to : `` 5 alliances shortlisted to execute Red - Dead 's phase I '' . The Jordan Times . 27 November 2016 . Retrieved 3
December 2016 . Jump up ^ David Bridger ; Samuel Wolk ( September 1976 ) . The New Jewish Encyclopedia . Behrman House , Inc. p. 109 . ISBN 978 - 0 - 87441 -
120 - 1 . Retrieved July 25 , 2011 . It was named the `` Dead Sea '' because of the fact that no living thing can exist there , since the water is extremely
salty and bitter . Jump up ^ See bitumen and asphalt for more about asphaltite . Jump up ^ `` Springs and quicksand at the Dead Sea '' . Retrieved August 27 ,
2008 .
</item 1>

<item 2>
Dead Sea
West Bank The Palestinian Dead Sea Coast is about 40 kilometres ( 25 miles ) long . The World Bank estimates that a Palestinian Dead Sea tourism industry could
generate $290 million of revenues per year and 2,900 jobs . However , Palestinians have been unable to obtain construction permits for tourism - related
investments on the Dead Sea . According to the World Bank , Officials in the Palestinian Ministry of Tourism and Antiquities state that the only way to apply
for such permits is through the Joint Committees established under the Oslo Agreement , but the relevant committee has not met with any degree of regularity
since 2000 . Chemical industry The southern basin of the Dead Sea as of 1817 - 18 , with the Lisan Peninsula and its ford ( now named Lynch Strait ) . North is
to the right . View of salt evaporation pans on the Dead Sea , taken in 1989 from the Space Shuttle Columbia ( STS - 28 ) . The southern half is separated from
the northern half at what used to be the Lisan Peninsula because of the fall in level of the Dead Sea . View of the mineral evaporation ponds almost 12 years
later ( STS - 102 ) .
</item 2>

<item 3>
Dead Sea
Tourism and leisure Ein Bokek , a resort on the Israeli shore British mandate period A golf course named for Sodom and Gomorrah was built by the British at
Kalia on the northern shore . Israel The first major Israeli hotels were built in nearby Arad , and since the 1960s at the Ein Bokek resort complex . Israel has
15 hotels along the Dead Sea shore , generating total revenues of $291 million in 2012 . Most Israeli hotels and resorts on the Dead Sea are on a six -
kilometre ( 3.7 - mile ) stretch of the southern shore . Jordan Kempinski Hotel , one of the many hotels on the Jordanian shore On the Jordanian side , nine
international franchises have opened seaside resort hotels near the King Hussein Bin Talal Convention Center , along with resort apartments , on the eastern
shore of the Dead Sea . The 9 hotels have boosted the Jordanian side 's capacity to 2,800 rooms . On November 22 , 2015 , the Dead Sea panorama road was
included along with 40 archaeological locations in Jordan , to become live on Google Street View .
</item 3>

<item 4>
Dead Sea
Dead Sea - wikipedia Dead Sea Jump to : navigation , search For the novel , see Dead Sea ( novel ) . Dead Sea ים המלח ‬ ( in Hebrew ) البحر الميت ( in Arabic )
A view of the sea from the Israeli shore Location Israel Jordan Palestine Coordinates 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500
Coordinates : 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500 Lake type Endorheic Hypersaline Primary inflows Jordan River Primary
outflows None Catchment area 41,650 km ( 16,080 sq mi ) Basin countries Israel Jordan Palestine Max. length 50 km ( 31 mi ) ( northern basin only ) Max . width
15 km ( 9.3 mi ) Surface area 605 km ( 234 sq mi ) ( 2016 ) Average depth 199 m ( 653 ft ) Max .
</item 4>

<item 5>
Dead Sea
In Roman and Byzantine times , sugarcane , henna , and sycamore fig all made the lower Jordan valley wealthy . One of the most valuable products produced by
Jericho was the sap of the balsam tree , which could be made into perfume . By the 19th century , Jericho 's fertility had disappeared . Human settlement There
are several small communities near the Dead Sea . These include Ein Gedi , Neve Zohar and the Israeli settlements in the Megilot Regional Council : Kalya ,
Mitzpe Shalem and Avnat . There is a nature preserve at Ein Gedi , and several Dead Sea hotels are located on the southwest end at Ein Bokek near Neve Zohar .
Highway 90 runs north - south on the Israeli side for a total distance of 565 km ( 351 mi ) from Metula on the Lebanese border in the north to its southern
terminus at the Egyptian border near the Red Sea port of Eilat . Potash City is a small community on the Jordanian side of the Dead Sea , and others including
Suweima .
</item 5>

<item 6>
Dead Sea
`` 9 '' . Antiquities of the Jews . 1 . Jump up ^ Found today in the Shrine of the Book at the Israel Museum of Jerusalem Jump up ^ `` Sodomite salt could cause
blindness '' . Archived from the original on 2009 - 08 - 15 . Jump up ^ A synagogue mosaic floor ( circa 100 BCE ) at Ein Gedi repeats the Mishna , portraying a
curse on whoever reveals the town 's secret persimmon recipe . Papyrus parchments found in caves near the Dead Sea document the vast amount of cultivated land
in the area , especially persimmon trees , but also olive and date trees Jump up ^ `` History of the Dead Sea - Discover the Dead Sea with Us ! '' . 1 July 2016
. Jump up ^ `` ' The unfortunate Costigan ' , first surveyor of the Dead Sea '' . 25 February 2013 . ^ Jump up to : World Bank , Poverty Reduction and Economic
Management Department , Area C and the Future of the Palestinian Economy , October 2 , 2013 Jump up ^ `` Dead Sea , Aqaba hotels packed during Eid Al Fitr
holiday '' . The Jordan Times .
</item 6>

<item 7>
Dead Sea
There are no outlet streams . The Mujib River , biblical Arnon , is one the larger water sources of the Dead Sea other than the Jordan . The Wadi Mujib valley ,
420 m below the sea level in the southern of Jordan valley , is a biosphere reserve , with an area of 212 km ( 82 sq mi ) . Other more substantial sources are
Wadi Darajeh ( Arabic ) / Nahal Dragot ( Hebrew ) , and Nahal Arugot . Wadi Hasa ( biblical Zered ) is another wadi flowing into the Dead Sea . Rainfall is
scarcely 100 mm ( 4 in ) per year in the northern part of the Dead Sea and barely 50 mm ( 2 in ) in the southern part . The Dead Sea zone 's aridity is due to
the rainshadow effect of the Judaean Mountains . The highlands east of the Dead Sea receive more rainfall than the Dead Sea itself . To the west of the Dead Sea
, the Judaean mountains rise less steeply and are much lower than the mountains to the east .
</item 7>

<item 8>
Dead Sea
The Jordan Times . 10 July 2016 . Retrieved 12 July 2016 . Jump up ^ `` Google Street View '' . Jump up ^ `` Wealth From The Dead Sea '' . Popular Mechanics .
Chicago : Hearst Magazines . 54 ( 5 ) : 794 -- 798 . November 1930 . Jump up ^ Hurlbert , Stuart H. ( 6 December 2012 ) . `` Saline Lakes V : Proceedings of the
Vth International Symposium on Inland Saline Lakes , held in Bolivia , 22 -- 29 March 1991 '' . Springer Science & Business Media -- via Google Books . Jump up
^ Schechter , Asher ( 14 April 2013 ) . `` Who Really Owns the Dead Sea ? '' -- via Haaretz . Jump up ^ `` Overview of Middle East Water Resources_Dead Sea '' .
Jewish Virtual Library . December 1998 . Retrieved 31 May 2014 . Jump up ^ C. Klein ; A. Flohn . Contribution to the Knowledge in the Fluctuations of the Dead
Sea Level . 38 .
</item 8>

<item 9>
Dead Sea
Year Water level ( m ) Surface ( km ) 1930 − 390 1050 1980 − 400 680 − 407 675 − 411 670 − 417 662 − 423 655 2016 − 430.5 605 Sources : Israel Oceanographic and
Limnological Research , Haaretz , Jewish Virtual Library , Jordan Valley Authority . In October 2009 , the Jordanians announced accelerated plans to extract
around 300 million cubic metres ( 11 billion cubic feet ) of water per year from the Red Sea , desalinate it for use as fresh water and send the waste water to
the Dead Sea by tunnel , despite concerns about inadequate time to assess the potential environmental impact . According to Jordan 's minister for water ,
General Maysoun Zu'bi , this project could be considered as the first phase of the Red Sea -- Dead Sea Water Conveyance . In December 2013 , Israel , Jordan and
the Palestinian Authority signed an agreement for laying a water pipeline to link the Red Sea with the Dead Sea . The pipeline will be 180 km ( 110 mi ) long
and is estimated to take up to five years to complete .
</item 9>

<item 10>
Dead Sea
With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity
makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9
mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River . The Dead Sea has attracted visitors from around
the Mediterranean basin for thousands of years . It was one of the world 's first health resorts ( for Herod the Great ) , and it has been the supplier of a
wide variety of products , from asphalt for Egyptian mummification to potash for fertilisers . People also use the salt and the minerals from the Dead Sea to
create cosmetics and herbal sachets . The Dead Seawater has a density of 1.24 kg / litre , which makes swimming similar to floating . The Dead Sea is receding
at an alarming rate .
</item 10>

<item 11>
Dead Sea
Jordanian Dead Sea mineral industries generate about $1.2 billion in sales ( equivalent to 4 percent of Jordan 's GDP ) . West Bank The Palestinian Dead Sea
Coast is about 40 kilometres ( 25 miles ) long . The Palestinian economy is unable to benefit from Dead Sea chemicals due to restricted access , permit issues
and the uncertainties of the investment climate . The World Bank estimates that a Palestinian Dead Sea chemicals industry could generate $918 m incremental
value added per year , `` almost equivalent to the contribution of the entire manufacturing sector of Palestinian territories today '' . Extraction Both
companies , Dead Sea Works Ltd. and Arab Potash , use extensive salt evaporation pans that have essentially diked the entire southern end of the Dead Sea for
the purpose of producing carnallite , potassium magnesium chloride , which is then processed further to produce potassium chloride . The ponds are separated by
a central dike that runs roughly north - south along the international border . The power plant on the Israeli side allows production of magnesium metal ( by a
subsidiary , Dead Sea Magnesium Ltd . ) .
</item 11>

<item 12>
Dead Sea
Retrieved 31 May 2014 . Jump up ^ Eng . Sa'ad Abu Hammour , JVA . `` River Basin Management '' ( PDF ) . Jordan Valley Authority . Retrieved 31 May 2014 . Jump
up ^ `` Jordan to refill shrinking Dead Sea '' . Daily Telegraph . 10 October 2009 . Jump up ^ Sherwood , Harriet ( 2013 - 12 - 09 ) . `` Dead Sea neighbours
agree to pipeline to pump water from Red Sea '' . The Guardian . Jump up ^ Catholic Online . `` Dead Sea Dying : Levels of salt water are dropping by three feet
annually '' . Jump up ^ `` The Dead Sea : Image of the Day '' . Further reading The World Bank - ' The Red Sea - Dead Sea Water Conveyance Study Program ' -
2013 , and source of basic data on the Dead Sea . Yehouda Enzel , et al.
</item 12>

<item 13>
Dead Sea
depth 298 m ( 978 ft ) ( elevation of deepest point , 728 m BSL ( below sea level ) , minus current surface elevation ) Water volume 114 km ( 27 cu mi ) Shore
length 135 km ( 84 mi ) Surface elevation − 430.5 m ( − 1,412 ft ) ( 2016 ) References Shore length is not a well - defined measure . Play media Short video
about the Dead Sea from the Israeli News Company The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al -
Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea
level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world .
</item 13>

<item 14>
Dead Sea
Yehouda Enzel , et al. , eds ( 2006 ) New Frontiers in Dead Sea Paleoenvironmental Research , Geological Society of America , ISBN 0 - 8137 - 2401 - 5 Niemi ,
Tina M. , Ben - Avraham , Z. , and Gat , J. , eds. , 1997 , The Dead Sea : The Lake and Its Setting : N.Y. , Oxford University Press , 286 p . World Bank ,
Poverty Reduction and Economic Management Department , Area C and the Future of the Palestinian Economy , October 2 , 2013 External links Media related to Dead
Sea at Wikimedia Commons Dead Sea travel guide from Wikivoyage ( Israeli and West Bank part and Jordanian part ) The dictionary definition of Dead Sea at
Wiktionary Earth 's oceans and seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea
Laptev Sea Lincoln Sea Prince Gustav Adolf Sea Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea
Archipelago Sea Argentine Sea Baffin Bay
</item 14>

<item 15>
Dead Sea
Along the southwestern side of the lake is a 210 m ( 700 ft ) tall halite formation called `` Mount Sodom '' . Natural History There are two contending
hypotheses about the origin of the low elevation of the Dead Sea . The older hypothesis is that the Dead Sea lies in a true rift zone , an extension of the Red
Sea Rift , or even of the Great Rift Valley of eastern Africa . A more recent hypothesis is that the Dead Sea basin is a consequence of a `` step - over ''
discontinuity along the Dead Sea Transform , creating an extension of the crust with consequent subsidence . Around 3.7 million years ago , what is now the
valley of the Jordan River , Dead Sea , and the northern Wadi Arabah was repeatedly inundated by waters from the Mediterranean Sea . The waters formed in a
narrow , crooked bay that is called by geologists the Sedom Lagoon , which was connected to the sea through what is now the Jezreel Valley . The floods of the
valley came and went depending on long - scale climate change . The Sedom Lagoon deposited beds of salt that eventually became 2.5 km ( 1.55 mi ) thick .
</item 15>

<item 16>
Dead Sea
In January 2015 it was reported that the level of water is now dropping by 1 m ( 3 ft ) a year . On 27 November 2016 , it was announced that the Jordanian
government is shortlisting five consortiums to implement the project . Jordan 's ministry of Water and Irrigation said that the $100 million first phase of the
project will begin construction in the first quarter of 2018 , and will be completed by 2021 . Views in 1972 , 1989 , and 2011 compared See also Red Sea -- Dead
Sea Water Conveyance Aral Sea Dead Sea Works Great Salt Lake List of drying lakes List of places on land with elevations below sea level Mediterranean -- Dead
Sea Canal Benjamin Elazari Volcani World Discoveries III : Dead Sea References ^ Jump up to : `` Virtual Israel Experience : The Dead Sea '' . Jewish Virtual
Library . Retrieved 21 January 2013 . ^ Jump up to : `` The Dead Sea Is Dying Fast : Is It Too Late to Save It , or Was It Always a Lost Cause ? '' . Haaretz. 7
October 2016 .
</item 16>

<item 17>
Dead Sea
Highway 65 runs north - south on the Jordanian side from near Jordan 's northern tip down past the Dead Sea to the port of Aqaba . Human History Mount Sodom ,
Israel , showing the so - called `` Lot 's Wife '' pillar ( made of halite like the rest of the mountain ) A cargo boat on the Dead Sea as seen on the Madaba
Map , from the 6th century AD Biblical period Dwelling in caves near the Dead Sea is recorded in the Hebrew Bible as having taken place before the Israelites
came to Canaan , and extensively at the time of King David . Just northwest of the Dead Sea is Jericho . Somewhere , perhaps on the southeastern shore , would
be the cities mentioned in the Book of Genesis which were said to have been destroyed in the time of Abraham : Sodom and Gomorra ( Genesis 18 ) and the three
other `` Cities of the Plain '' , Admah , Zeboim and Zoar ( Deuteronomy 29 : 23 ) . Zoar escaped destruction when Abraham 's nephew Lot escaped to Zoar from
Sodom ( Genesis 19 : 21 - 22 ) .
</item 17>

<item 18>
Dead Sea
The Greeks called it Lake Asphaltites ( Attic Greek ἡ Θάλαττα ἀσφαλτῖτης , hē Thálatta asphaltĩtēs , `` the Asphaltite sea '' ) . Geography Satellite photograph
showing the location of the Dead Sea east of the Mediterranean Sea The Dead Sea is an endorheic lake located in the Jordan Rift Valley , a geographic feature
formed by the Dead Sea Transform ( DST ) . This left lateral - moving transform fault lies along the tectonic plate boundary between the African Plate and the
Arabian Plate . It runs between the East Anatolian Fault zone in Turkey and the northern end of the Red Sea Rift offshore of the southern tip of Sinai . It is
here that the Upper Jordan River / Sea of Galilee / Lower Jordan River water system comes to an end . The Jordan River is the only major water source flowing
into the Dead Sea , although there are small perennial springs under and around the Dead Sea , forming pools and quicksand pits along the edges . There are no
outlet streams .
</item 18>

<item 19>
Dead Sea
The remoteness of the region attracted Greek Orthodox monks since the Byzantine era . Their monasteries , such as Saint George in Wadi Kelt and Mar Saba in the
Judaean Desert , are places of pilgrimage . Modern times In the 19th century the River Jordan and the Dead Sea were explored by boat primarily by Christopher
Costigan in 1835 , Thomas Howard Molyneux in 1847 , William Francis Lynch in 1848 , and John MacGregor in 1869 . The full text of W.F. Lynch 's 1949 book
Narrative of the United States ' Expedition to the River Jordan and the Dead Sea is available online . Charles Leonard Irby and James Mangles travelled along
the shores of the Dead Sea already in 1817 - 18 , but did n't navigate on its waters . World 's lowest ( dry ) point , Jordan , 1971 Explorers and scientists
arrived in the area to analyze the minerals and research the unique climate .
</item 19>

<item 20>
Dead Sea
. Haaretz. 7 October 2016 . Archived from the original on 22 December 2016 . ^ Jump up to : Dead Sea Data Summary 2015. Water Authority of Israel . The World
Bank - ' The Red Sea - Dead Sea Water Conveyance Study Program ' - 2013 Archived 2013 - 09 - 15 at the Wayback Machine ... ^ Jump up to : `` Long - Term changes
in the Dead Sea '' . Israel Oceanographic and Limnological Research - Israel Marine Data Center ( ISRAMAR ) . ^ Jump up to : The first article al - is
unnecessary and usually not used . Jump up ^ `` Israel and Jordan Sign ' Historic ' $900 Million Deal to Save the Dead Sea '' . Newsweek . Jump up ^ Goetz ,
P.W. , ed. ( 1986 ) . `` The New Encyclopædia Britannica ( 15th ed . ) '' . 3 . Chicago : 937 . Jump up ^ RW McColl , ed. ( 2005 ) . Encyclopedia of world
geography . Facts on File . p.
</item 20>
=== END ITEM id=5e5c87dbe5330fb8 ===
