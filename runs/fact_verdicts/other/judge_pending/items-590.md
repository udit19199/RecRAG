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

=== ITEM id=861404f0768ef102 ===
Gold sentences and facts:
Sentence 0: In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale . Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with as much force or timeliness as regular crime .
  Fact 0.0: In the United States, there is an Animal Welfare Act.
  Fact 0.1: The Animal Welfare Act was produced in 1966.
  Fact 0.2: The Animal Welfare Act protects animals in acts of research, transportation, and sale.
  Fact 0.3: Under the Animal Welfare Act, animals are generally protected from any torture, neglect, or killing.
  Fact 0.4: Many amendments have been made to the Animal Welfare Act to keep it updated.
  Fact 0.5: To be charged for animal abuse, there has to be prosecution and a trial.
  Fact 0.6: Only one act covers the entire United States.
  Fact 0.7: There are more current laws surrounding animal rights, and these laws vary by state.
  Fact 0.8: There are policies and severe consequences for animal abuse.
  Fact 0.9: Animal abuse laws are not normally enforced with as much force or timeliness as regular crime.

Retrieved items:
<item 1>
Animal rights movement
, the Animal Enterprise Terrorism Act ) and does not economically or politically challenge extant systems . Smaller factions include groups focused around faith
- based animal rights theory and veganarchists , whose approach is characterized by a critique of capitalism on the grounds that it has led to mass nonhuman ,
human , and environmental exploitation . Such factionalizing , researchers have pointed out , is common to social movements and plays a role in sustaining their
health . History ( edit ) Further information : 20th century : Increase in animal use ; animal rights movement , Gary Francione , Tom Regan , Richard D. Ryder ,
and Peter Singer The Animal Rights Movement traces back to the animal protection movement in Victorian England , which was initiated by aristocratic moral
crusaders in response to the poor treatment of urban workhorses and stray dogs .
</item 1>

<item 2>
Animal rights movement
.. Movement Groups Animal Aid Animal Legal Defense Fund Animal Liberation Front British Union for the Abolition of Vivisection Centre for Animals and Social
Justice Chinese Animal Protection Network Direct Action Everywhere Farm Animal Rights Movement Great Ape Project Hunt Saboteurs Association In Defense of
Animals Korea Animal Rights Advocates Last Chance for Animals Mercy for Animals New England Anti-Vivisection Society Oxford Centre for Animal Ethics Oxford
Group People for the Ethical Treatment of Animals United Poultry Concerns more ... Parties AAEVP ( Canada ) Animal Justice Party ( Australia ) Animal Welfare
Party ( UK ) PACMA ( Spain ) Party for the Animals ( Netherlands ) Partito Animalista Italiano ( Italy ) Tierschutzpartei ( Germany ) V - Partei3 ( Germany )
People -- Animals -- Nature ( Portugal ) more ... Media Books Animals ' Rights : Considered in Relation to Social Progress ( 1894 ) Animals , Men and Morals (
1971 ) Animal Liberation ( 1975 ) The Case for Animal Rights ( 1983 ) The Lives of Animals ( 1999 ) Striking at the Roots ( 2008 ) An American Trilogy ( 2009 )
more ...
</item 2>

<item 3>
Animal rights movement
An inclusive movement with strong group solidarity would decrease opportunity costs associated with participating ( e.g. , social stigmatization , lack of
alternatives , legal persecution ) and thus serve to increase and sustain participation in the movement . Current status of the movement ( edit ) The movement
is no longer viewed as hovering on the fringe . In the 1980s and 1990s , it was joined by a wide variety of academics and professionals , including lawyers ,
physicians , psychologists , veterinarians , and former vivisectionists , and is now a common subject of study in philosophy departments in Europe and North
America . Animal law courses are taught in 92 out of 180 law schools in the U.S. , and the movement has gained the support of senior legal scholars , including
Alan Dershowitz and Laurence Tribe of Harvard Law School . Chapters of animal rights law have been created in several state bar associations , and resolutions
related to animal rights are regularly proposed within the American Bar Association . In the 1980s , the movement became associated with punk subculture and
ideologies , particularly straight edge hardcore punk in the United States and anarcho - punk in the United Kingdom .
</item 3>

<item 4>
Animal rights movement
This association continues on into the 21st century , as evidenced by the prominence of vegan punk events such as Fluff Fest in Europe . Michael Socarras of
Greenberg Traurig told the Association of American Medical Colleges : `` There is a very important shift under way in the manner in which many people in law
schools and in the legal profession think about animals . This shift has not yet reached popular opinion . However , in ( the U.S. ) , social change has and can
occur through the courts , which in many instances do not operate as democratic institutions . Therefore , the evolution in elite legal opinion is extremely
significant ... '' Philosophical and legal aims ( edit ) Further information : Main animal rights philosophical approaches and Veganarchism The movement aims to
include animals in the moral community by putting the basic interests of non-human animals on an equal footing with the basic interests of human beings . A
basic interest would be , for example , not being made to suffer pain on behalf of other individual human or non-human animals . The aim is to remove animals
from the sphere of property and to award them personhood ; that is , to see them awarded legal rights to protect their basic interests .
</item 4>

<item 5>
Animal rights movement
ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 015 - 9593 - 4 . ^ Jump up to : Wrenn , Corey Lee ( 2014 - 04 - 01 ) . `` Abolition Then and Now : Tactical
Comparisons Between the Human Rights Movement and the Modern Nonhuman Animal Rights Movement in the United States '' . Journal of Agricultural and Environmental
Ethics. 27 ( 2 ) : 177 -- 200 . ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 013 - 9458 - 7 . ^ Jump up to : Evans , Erin ( 2010 - 07 - 01 ) . `` Constitutional
Inclusion of Animal Rights in Germany and Switzerland : How Did Animal Protection Become an Issue of National Importance ? '' . Society & Animals . 18 ( 3 ) :
231 -- 250 . ISSN 1568 - 5306 . doi : 10.1163 / 156853010X510762 . Jump up ^ `` Ethics : Animals . ''
</item 5>

<item 6>
Animal rights movement
Other early influences include : Upton Sinclair 's 1906 novel The Jungle , which drew attention to obscured slaughterhouse operations ; Henry Salt 's treatises
on nonhuman animal rights ; which drew from human abolitionist arguments for recognizing personhood of people considered to be property ; and the Alcott House
of New England , a community serving as a stop on the Underground Railroad and requiring its residents to eat a vegan diet . Philosopher Peter Singer The
contemporary movement is regarded as having been founded in the UK in the early 1970s by a group of Oxford university post-graduate philosophy students , now
known as the `` Oxford Group '' . The group was led by Rosalind and Stanley Godlovitch , graduate students of philosophy who had recently become vegetarians .
The Godlovitches met John Harris and David Wood , also philosophy graduates , who were soon persuaded of the arguments in favour of animal rights and themselves
became vegetarian . The group began to actively raise the issue with pre-eminent Oxford moral philosophers , including Professor Richard Hare , both personally
and in lectures . Their approach was based not on sentimentality ( `` kindness to dumb animals ' ) , but on the moral rights of animals .
</item 6>

<item 7>
Animal rights movement
They soon developed ( and borrowed ) a range of powerful arguments in support of their views , so that Oxford clinical psychologist Richard Ryder , who was
shortly to become part of the group , writes that `` rarely has a cause been so rationally argued and so intellectually well armed . '' It was a 1965 article by
novelist Brigid Brophy in The Sunday Times which was pivotal in helping to spark the movement . Brophy wrote : `` The relationship of Homo sapiens ( humans ) to
the other animals is one of unremitting exploitation . We employ their work ; we eat and wear them . We exploit them to serve our superstitions : whereas we
used to sacrifice them to our gods and tear out their entrails in order to foresee the future , we now sacrifice them to science , and experiment on their
entrail in the hope -- or on the mere offchance -- that we might thereby see a little more clearly into the present . '' The philosophers found this article and
were inspired by its vigorous unsentimental polemic . At about the same time , Ryder wrote three letters to the Daily Telegraph in response to Brophy 's
arguments .
</item 7>

<item 8>
Animal rights movement
It has been noted that the power of the animal rights movement in the United States is centralized in professionalized nonprofit organizations that prefer
moderated goals of welfare reform and tend to be isomorphic . The abolitionist faction diagnoses the problem as one of nonhuman animal use , offers a prognosis
including vegan outreach , and employ action frames including a rational and theoretic focus . Gary Francione , a leader in abolitionism , formed his approach
in response to the traditional movement 's focus on policy reform . Members of the abolitionist faction view policy reform as counterproductive and rely on
nonviolent education and moral suasion in their repertoire of contention . They see the promotion of veganism as a low - opportunity cost means of creating an
antispeciesist culture and posing an economic threat to the animal agriculture industrial complex . The direct action or militant faction includes in its
repertoire of contention property damage , open releases , intimidation , and direct violence . With these , they offer a prognosis to the problem of animal use
that focuses on changing society through force and fear . Animal rights actors often reject this faction , pointing to violence as a counterproductive tactic
that invites repression ( e.g.
</item 8>

<item 9>
Animal rights movement
In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale .
Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order
to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more
current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with
as much force or timeliness as regular crime . Strategy and Tactical repertoires ( edit ) Use of New information communication technologies ( ICTs ) ( edit )
New media , such as the Internet and email , have been used by Animal Rights Movement actors and countermovement actors in a variety of capacities . Radical
factions in the movement rely on websites , blogs , podcasts , videos , and online forums to engage in vegan outreach and other mobilization efforts and build
alliances , thus overcoming exclusion by dominant factions . The use of Internet has allowed the animal rights movement to spread transnationally .
</item 9>

<item 10>
Animal rights movement
John Lewis , a Deputy Assistant Director for Counterterrorism at the FBI , stated in a 60 Minutes interview that these groups `` have caused over $100 million
worth of damage nationwide '' , and that `` there are more than 150 investigations of eco-terrorist crimes underway '' . `` Animal Enterprise Terrorism Act '' ,
the legislation which allows federal authorities to `` help prevent , better investigate , and prosecute individuals who seek to halt biomedical research
through acts of intimidation , harassment , and violence '' was adopted in the USA in 2006 . It has also been described as having ' a chilling effect ' on free
speech . Inter-movement activity ( edit ) Radical animal rights factions address injustices against a variety of groups , therein emphasizing a connection
between discrimination against humans and discrimination against nonhuman animals . An intersectional orientation is seen online , on websites and social media
, and also in offline activity . In Turkey , animal rights groups commonly join other social movements by aligning with online and offline campaigns . In
Istanbul 's 2013 Gezi Park protests , which began as an environmental movement against urban development efforts , various social movement groups participated .
</item 10>
=== END ITEM id=861404f0768ef102 ===

=== ITEM id=b712be44b7cae817 ===
Gold sentences and facts:
Sentence 0: Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.
  Fact 0.0: Pulandian District is one of the seven districts under the administration of Dalian.
  Fact 0.1: Pulandian District is located in the south of Liaoning province, People's Republic of China.
Sentence 1: Hailar District (Mongolian: ᠬᠠᠶᠢᠯᠠᠷ ᠲᠣᠭᠣᠷᠢᠭ "Qayilar toɣoriɣ" Хайлаар тойрог, Cyrillic: Хайлаар дүүрэг, "Khailaar düüreg"; ) is an urban district that serves as the seat of the prefecture-level city Hulunbuir in northeastern Inner Mongolia, China.
  Fact 1.0: Hailar District's Mongolian name is ᠬᠠᠶᠢᠯᠠᠷ ᠲᠣᠭᠣᠷᠢᠭ, romanized as Qayilar toɣoriɣ.
  Fact 1.1: Hailar District's Mongolian name in Cyrillic script is Хайлаар тойрог.
  Fact 1.2: Hailar District's Cyrillic name is Хайлаар дүүрэг, romanized as Khailaar düüreg.
  Fact 1.3: Hailar District is an urban district.
  Fact 1.4: Hailar District serves as the seat of the prefecture-level city Hulunbuir.
  Fact 1.5: Hailar District is located in northeastern Inner Mongolia, China.

Retrieved items:
<item 1>
Hispar Muztagh
Hispar Muztagh is a sub-range of the Karakoram mountain range.

 It is located in the Gojal region of Gilgit-Baltistan, Pakistan, north of Hispar Glacier, south of Shimshal Valley, and east of the Hunza Valley.

 It is the second highest sub-range of the Karakoram, the highest being the Baltoro Muztagh.

 The highest mountain in the range is Distaghil Sar (7,885m/25,869 ft).
</item 1>

<item 2>
Shuangta, Pulandian
Shuangta () is a town under the administration of Pulandian City in southern Liaoning province, China, located 58 km northeast of downtown Pulandian and about
120 km northeast of Dalian.

 , it has 9 villages under its administration.
</item 2>

<item 3>
Qinghe District, Tieling
Qinghe District () is a district of Tieling, Liaoning province, People's Republic of China.

 However, it is located closer to Kaiyuan City than it is to downtown Tieling, which lies 39 km to the southwest.
</item 3>

<item 4>
Ruili Border Economic Cooperation Zone
Ruili Border Economic Cooperation Zone (RLBECZ) is a Chinese State Council-approved Industrial Park based in Ruili City, Dehong Prefecture, Yunnan, China,
founded in 1992 and was established to promote trade between China and Myanmar.

 The zone connects Ruili with Man-wing City.
</item 4>

<item 5>
Kezhen Peak
Kezhen Peak, also known as Karpogo Sar, is a mountain in the Karakoram mountain range.

 It is located in the Xinjiang Autonomous Region of China.
</item 5>

<item 6>
Dali–Ruili Railway
The Dali–Ruili Railway or Darui Railway (), is a single-track electrified railroad under construction in Yunnan Province of Southwest China.

 The line is slated to run 336.39 km from Dali in central Yunnan to Ruili in southwestern Yunnan on the border with Myanmar.

 The line traverses rugged terrain, and bridges and tunnels will account for 75% of the total track length, including a 36-km tunnel through the Gaoligong
Mountains.

 Construction began in May 2011 and is scheduled to take six years.

 Cities and towns along route include Dali, Yangbi Yi Autonomous County, Yongping County, Baoshan, Mang City (also known as Mangshi or Dehong) and Ruili.
</item 6>

<item 7>
Momhil Sar
Momhil Sar, or Mumhail Sar as pronounced in Wakhi is at 7343 m above sea level, is the 64th highest mountain peak in the world.

 Mumhail Sar in Wakhi means the mountain that overlooks or is above Grandmother's cattle pen or paddock.

 It is situated in the Hispar Muztagh subrange of the Karakoram range, a few kilometres to the north-west of its parent peak Trivor.
</item 7>

<item 8>
Old Barag Banner
Old Barag Banner (Mongolian: ᠬᠠᠭᠤᠴᠢᠨ ᠪᠠᠷᠭᠤ ᠬᠣᠰᠢᠭᠤ Қаучин Бару қосиу "Qaɣučin Barɣu qosiɣu"; ) is a banner of northeastern Inner Mongolia, People's Republic of
China.

 It is located 28 km from Hailar District, the administrative centre of Hulunbuir City, which administers this banner.
</item 8>

<item 9>
Dehradun
Dehradun ( ) or Dehra Dun is the capital city of Uttarakhand, a state in the northern part of India.

 Located in the Garhwal region, it lies 236 km north of India's capital New Delhi and is one of the "Counter Magnets" of the National Capital Region (NCR) being
developed as an alternative centre of growth to help ease the migration and population explosion in the Delhi metropolitan area and creation highways to
establish a smart city at Dehradun.
</item 9>

<item 10>
Mingli Sar
Mingli Sar is a mountain located in the Shimshal valley in Gilgit-Baltistan, Pakistan.

 The mountain, located in the Karakoram mountain range, is 6050 meters high and located at the southernmost part of the Pamir mountain range.

 It was first climbed in 1988 by the famous Pakistani climber Nazir Sabir.

 Shimshal lake sits at the base of the mountain.

 China is located to the north, while to the left is the Hindukush mountain range.

 K2 is located on the south eastern side of the valley.
</item 10>

<item 11>
Distaghil Sar
Disteghil Sar or Distaghil Sar (Urdu: ‎ ) is the highest mountain in the Hispar Muztagh, a subrange of the Karakoram mountain range, in Gilgit-Baltistan.

 It is the 19th highest mountain on earth and the 7th highest peak in Pakistan.

 Destghil sar is a Wakhi language word, that means "above the inner ranch."

 The mountain has an about 3 km long top ridge above 7400m with three distinct summits: (north)west 7885m, central 7760 m, and (south)east 7696m or 7535m ().
</item 11>

<item 12>
Hulunbuir
Hulunbuir or Hulun Buir (Mongolian: ; , "Hūlúnbèi'ěr") is a region that is governed as a prefecture-level city in northeastern Inner Mongolia, in China.

 Its administrative center is located at Hailar District, its largest urban area.

 Major scenic features are the high steppes of the Hulun Buir grasslands, the Hulun and Buir lakes (the latter partially in Mongolia), and the Khingan range.

 Hulun Buir borders Russia to the north and west, Mongolia to the south and west, Heilongjiang province to the east and Hinggan League to the direct south.

 Hulunbuir is a linguistically diverse area: next to Mandarin Chinese, Mongolian dialects such as Khorchin and Buryat, the Mongolic language Dagur and some
Tungusic languages are spoken there.
</item 12>

<item 13>
Ruili
Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.

 It is a major border crossing between China and Myanmar, with the town of Muse located across the border.
</item 13>

<item 14>
Yutmaru Sar
Yutmaru Sar is a mountain in the Hispar mountain range, a subrange of the Karakoram.

 At an elevation of 7283 m it is the 88th highest mountain in the world.

 Yutmaru Sar is located in Gilgit-Baltistan, Pakistan.

 It was first climbed in 1980.
</item 14>

<item 15>
India
India, officially the Republic of India ("Bhārat Gaṇarājya"), is a country in South Asia.

 It is the seventh-largest country by area, the second-most populous country (with over 1.2 billion people), and the most populous democracy in the world.

 It is bounded by the Indian Ocean on the south, the Arabian Sea on the southwest, and the Bay of Bengal on the southeast.

 It shares land borders with Pakistan to the west; China, Nepal, and Bhutan to the northeast; and Myanmar (Burma) and Bangladesh to the east.

 In the Indian Ocean, India is in the vicinity of Sri Lanka and the Maldives.

 India's Andaman and Nicobar Islands share a maritime border with Thailand and Indonesia.
</item 15>

<item 16>
Hailar District
Hailar District (Mongolian: ᠬᠠᠶᠢᠯᠠᠷ ᠲᠣᠭᠣᠷᠢᠭ "Qayilar toɣoriɣ" Хайлаар тойрог, Cyrillic: Хайлаар дүүрэг, "Khailaar düüreg"; ) is an urban district that serves as
the seat of the prefecture-level city Hulunbuir in northeastern Inner Mongolia, China.

 Hulunbuir, due to its massive size, is a city in administrative terms only, being mainly grassland and rural.

 Hailar, therefore, is a "de facto" city.

 Hailar can also refer to the urban area around the Hailar district, with Hulunbuir being the wider geographical region that contains the urban area.
</item 16>

<item 17>
The Crown (mountain)
The Crown, also known as Huang Guan Shan and sometimes Crown Peak, is a mountain in the Karakoram mountain range in China.

 It is located in the Xinjiang Uyghur Autonomous Region of China.

 Its summit has an elevation of 7295 m and it is the highest peak in the Yengisogat subrange of the Karakoram.
</item 17>

<item 18>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 18>

<item 19>
Passu Sar
Passu Sar (Urdu: ‎ ; or Passu Sar, Passu I) is a mountain peak in the Batura Muztagh, a sub-range of the Karakoram mountain range, located in the Gilgit
District of Gilgit-Baltistan, Pakistan, west of the Hunza Valley.

 It is the high point of the Passu massif, which also includes Passu Diar (or "Passu East", "Pasu II").

 The peak lies on the main ridge of the Batura Muztagh, about 7 km (4 mi) east of Batura Sar.
</item 19>

<item 20>
Ghorahi
Ghorahi (Nepali: घोराही उपमहानगरपालिका) is the largest sub-metropolitan and seventh largest city of Nepal.

 The city (formerly Tribhuvannagar) lies in Province no 5 in Mid-Western part of Nepal .

It is the largest city of Dang Deukhuri District of southwest Nepal.

 Located in the Inner Terai region, it lies 413 kilometres (257 mi) south-west of Nepal's capital Kathmandu and is one of the "Counter Magnets" being developed
as an alternative centre of growth to help ease the migration and population explosion in the Kathmandu metropolitan area.It is the largest city of Rapti Region
and is surrounded by the Sivalik in the south and Mahabharat range of Hills in the north.
</item 20>
=== END ITEM id=b712be44b7cae817 ===

=== ITEM id=33f628369cb30eec ===
Gold sentences and facts:
Sentence 0: The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.
  Fact 0.0: The Battle of Okinawa is also known as 沖縄戦 (Okinawa-sen in Hepburn romanization) and as 'Uchinaa ikusa' in Okinawan.
  Fact 0.1: The Battle of Okinawa was codenamed Operation Iceberg.
  Fact 0.2: The Battle of Okinawa was a major battle of the Pacific War.
  Fact 0.3: The Battle of Okinawa was fought on the island of Okinawa.
  Fact 0.4: The Battle of Okinawa was fought by United States Marine and Army forces against the Imperial Japanese Army.
  Fact 0.5: The Battle of Okinawa included the largest amphibious assault in the Pacific War during World War II.
  Fact 0.6: The largest amphibious assault in the Pacific War was the April 1, 1945 invasion of Okinawa itself.
Sentence 1: Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.
  Fact 1.0: Operation Diadem was also referred to as the Fourth Battle of Monte Cassino.
  Fact 1.1: In Canada, Operation Diadem was called the Battle of the Liri Valley.
  Fact 1.2: Operation Diadem was an offensive operation undertaken by the Allies of World War II.
  Fact 1.3: The Allies in Operation Diadem included the U.S. Fifth Army.
  Fact 1.4: The Allies in Operation Diadem included the British Eighth Army.
  Fact 1.5: Operation Diadem took place in May 1944.
  Fact 1.6: Operation Diadem was part of the Italian Campaign of World War II.

Retrieved items:
<item 1>
Operation Diadem
Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by
the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.

 "Diadem" was supported by air attacks called Operation Strangle.

 The opposing force was the German 10th Army.
</item 1>

<item 2>
Battle of Manila (1574)
The Battle of Manilla (1574) was a battle in the Manila area mainly in the location of what is now Parañaque between Chinese pirates, led by Limahong and the
Spanish colonial forces and their native allies.

 The battle occurred on November 29, 1574 when Limahong's fleet landed in the town of Parañaque and from there, began to assault the fortifications of
Intramuros.

 Initially, the inhabitants where disorganized and Limahong's forces routed them.

 Furthermore, the Chinese killed the Master-of-Camp of the Spanish, Martin De Goiti.

 This caused them to delay their assault on Manila as Martin de Goiti's house was an obstacle in their march.

 However, upon the arrival of a certain Filipino hero called, Galo, resistance started to organize.

 Under Galo's command, they were able to resist China-born Limahong until Mexico-born Juan de Salcedo arrived from Ilocos with 300 Ilocano Warriors and Limahong
was defeated and eventually forced to retreat.

 Thereafter Limahong abandoned his plans to invade Manila and instead, set up a temporary kingdom in Pangasinan.
</item 2>

<item 3>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 3>

<item 4>
Battle of Bataan
The Battle of Bataan (7 January – 9 April 1942) represented the most intense phase of Imperial Japan's invasion of the Philippines during World War II.

 In January 1942, forces of the Imperial Japanese Army and Navy invaded Luzon along with several islands in the Philippine Archipelago after the bombing of the
American naval base at Pearl Harbor.

 The commander-in-chief of all Filipino and American forces in the islands, General Douglas MacArthur, consolidated all of his Luzon-based units on the Bataan
Peninsula to fight against the Japanese invaders.

 By this time, the Japanese controlled nearly all of Southeast Asia.

 The Bataan peninsula and the island of Corregidor were the only remaining Allied strongholds in the region.

 Despite a lack of supplies, Filipino and American forces managed to fight the Japanese for three months, engaging them initially in a fighting retreat
southward.

 As the combined Filipino and American forces made a last stand, the delay cost the Japanese valuable time and prevented immediate victory across the Pacific.
</item 4>

<item 5>
Allied invasion of Italy
The Allied invasion of Italy was the Allied amphibious landing on mainland Italy that took place on 3 September 1943 during the early stages of the Italian
Campaign of World War II.

 The operation was undertaken by General Sir Harold Alexander's 15th Army Group (comprising General Mark W. Clark and General Bernard Montgomery's British
Eighth Army) and followed the successful invasion of Sicily.

 The main invasion force landed around Salerno on 9 September on the western coast in Operation Avalanche, while two supporting operations took place in
Calabria (Operation Baytown) and Taranto (Operation Slapstick).
</item 5>

<item 6>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 6>

<item 7>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 7>

<item 8>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 8>

<item 9>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 9>

<item 10>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 10>

<item 11>
HMS Illustrious (87)
HMS "Illustrious" was the lead ship of her class of aircraft carriers built for the Royal Navy before World War II.

 Her first assignment after completion and working up was with the Mediterranean Fleet, in which her aircraft's most notable achievement was sinking one Italian
battleship and badly damaging two others during the Battle of Taranto in late 1940.

 Two months later the carrier was crippled by German dive bombers and was repaired in the United States.

 After sustaining damage on the voyage home in late 1941 by a collision with her sister ship "Formidable" , "Illustrious" was sent to the Indian Ocean in early
1942 to support the invasion of Vichy French Madagascar (Operation Ironclad).

 After returning home in early 1943, the ship was given a lengthy refit and briefly assigned to the Home Fleet.

 She was transferred to Force H for the Battle of Salerno in mid-1943 and then rejoined the Eastern Fleet in the Indian Ocean at the beginning of 1944.
</item 11>

<item 12>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 12>

<item 13>
List of sunken aircraft carriers
With the advent of heavier-than-air flight, the aircraft carrier has become a decisive weapon at sea.

 In 1911 aircraft began to be successfully launched and landed on ships with the successful flight of a Curtiss Pusher aboard the USS "Pennsylvania".

 The British Royal Navy pioneered the first aircraft carrier as floatplanes, as flying boats under performed compared to traditional land based aircraft.

 The first true aircraft carrier was the HMS "Argus" , launched in late 1917 with a complement of 20 aircraft, a flight deck of 550 ft and 68 ft wide.

 The last aircraft carrier sunk in wartime was the Japanese carrier "Amagi", in Kure Harbour in July 1945.

 The greatest loss of life was the 2,046 killed on the "Akitsu Maru"—a converted passenger liner with a small flight deck, carrying the Imperial Japanese Army's
64th Infantry Regiment.
</item 13>

<item 14>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 14>

<item 15>
Operation Epsom
Operation Epsom, also known as the First Battle of the Odon, was a British Second World War offensive that took place between 26 and 30 June 1944, during the
Battle of Normandy.

 The offensive was intended to outflank and seize the German-occupied city of Caen, an important Allied objective, in the early stages of Operation Overlord,
the Allied invasion of north-west Europe.
</item 15>

<item 16>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 16>

<item 17>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 17>

<item 18>
Operation Diadem order of battle
Operation Diadem order of battle is a listing of the significant formations that were involved in the fighting on the Winter Line and at the Anzio bridgehead
south of Rome during "Operation Diadem" in May - June 1944 which resulted in the Allied breakthrough at Cassino and the breakout at Anzio leading to the capture
of Rome.
</item 18>

<item 19>
Operation Kikusui
Operation Kikusui (菊水作戦 , Kikusui sakusen ) was a series of suicidal air attacks by Imperial Japanese forces during the Battle of Okinawa against Allied fleets
in the waters around Okinawa, as part of Operation Ten-Go.

 The name of the operation, "Kikusui", comes from the hata-jirushi of the samurai Kusunoki Masashige.
</item 19>

<item 20>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 20>
=== END ITEM id=33f628369cb30eec ===

=== ITEM id=0bee757f6d93d612 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Italian Title / RAI English Title 4Kids English title Italian air date American air date `` Una Fata a Gardenia '' / `` An Unexpected Event '' `` It Feels Like Magic '' 28 January 2004 ( 2004 - 01 - 28 ) 19 June 2004 While on summer vacation , Bloom , an ordinary 16 - year - old high school girl living on Earth , encounters a battle between a 17 - year - old fairy named Stella and an ogre named Knut . As Stella 's magic scepter is stolen , Bloom intervenes , discovering that she has magical powers and manages to turn the tide . Stella invites Bloom to attend Alfea , a school for fairies , to fully master her new powers . Knut returns with more ghouls and a troll , launching a surprise attack at Bloom 's home . Stella and Bloom call in the Specialists , a group of boys from Magix at Red Fountain , a school for boys , who capture the troll and defeat Knut . Sky , Brandon , Timmy , and Riven . The next morning , Bloom has agreed to go to Alfea . `` Benvenuti a Magix ! '' / `` Welcome to Magix ! '' `` More Than High School '' 30 January 2004 ( 2004 - 01 - 30 ) 26 June 2004 Bloom arrives at Alfea , under the name Princess Varanda of Callisto , a student who had declined her admission . She is introduced to her apartment mates , Musa , Tecna , and Flora . The girls then go for a day out in Magix City . While calling her parents , she spots Knut spying on her friends , and follows him . She learns that Knut is working for the Trix : three witches from the school of Cloud Tower named Icy , Darcy , and Stormy . After pitifully trying to defend herself , Bloom is captured by the Trix , but the other girls rescue her . Bloom reveals her real name . When the girls are caught sneaking back into school , Bloom confesses her real name to Headmistress Faragonda and discipline head Griselda , but Faragonda forgives her transgression and lets her attend the school . The girls agree on Bloom 's name for their group : The Winx . `` L'anello di Stella '' / `` Alfea College for Fairies '' `` Save the First Dance '' 2 February 2004 ( 2004 - 02 - 02 ) 3 July 2004 Alfea and the neighboring boys school , Red Fountain , prepare for a ball to begin the school year . However , Headmistress Griffon of Cloudtower plans to spoil the ball as revenge for being excluded . She picks The Trix 's suggestion of replacing the magic egg gifts with snake - rat eggs . While Bloom prepares her dress for the ball , she spots the Trix casting a spell on the eggs , so she tells her friends , and they reverse the spell in time for the ball . Later Bloom spots the Trix trying to steal Stella 's ring , and tries to fight them off , transforming in a fairy for the first time . Although the Trix are able to escape , the other Winx girls inform Bloom that Stella 's ring is safe and that they swapped the contents of the case with a baby duck ( Pepe ) that bonds with Icy . `` La palude di Melmamora '' / `` The Black - Mud Swamp '' `` The Voice of Nature '' 4 February 2004 ( 2004 - 02 - 04 ) 10 July 2004 As part of Professor Palladium 's field trip , the class must navigate the Black - Mud Swamp to reach a clearing in the Gloomy - Wood Forest by listening to nature and without using any magic . The boys from Red Fountain are transporting a troll prisoner but the Trix cause their aircraft to crash land , and the troll is freed . The Winx and the Red Fountain boys end up meeting in the swamp , and must work together , despite their differences , to find their way out . They encounter the troll who is harassing some other Alfea fairies , and chase him off , however , the Trix find the troll and send him away . Although the Red Fountain boys failed to deliver the troll , they remark they are starting to feel like a team . The Winx girls , although they finished last in their assignment , are commended by their teachers for their helping others . 5 5 `` Appuntamento al buio '' / `` Date with Disaster '' `` Date with Disaster '' 6 February 2004 ( 2004 - 02 - 06 ) 17 July 2004 While the Winx are on kitchen duty , Stella is invited on a date with Prince Sky ( Brandon ) at the brand - new Black Lagoon restaurant and also asks for help on picking out an outfit . While selecting her attire , Stella decides not to wear the ring of Solaria and gives it to Bloom for safekeeping ( believing she wo n't need her magic powers ) . The next morning , Stella starts acting completely different , becoming irritable and refusing to say antything about last night . During classes , Bloom notices that Stella is absent and goes back to their dorm to check , only to find Stella has torn the room apart ! An enraged Stella begins asks Bloom where her ring is , and eventually blasts her when she does n't say . Stella then suddenly vanishes , leaving the other four to find Prince Sky at Redfountain for information . To their shock , Sky says he worked out all night and he never wrote the invitation . The Winx then decide to find the Black Lagoon , only it does n't show up on Tecna 's map , and no one in the city seems to know where it is . Just as Musa is ready to quit , a strange man gives them the exact location . The girls find a beautiful restaurant on the edge of town , though Flora finds it strange how the gorgeous tree feels dead . She quickly reveals that an illusion has been cast ; revealing a run - down shack . The Winx venture inside and find Stella who begins attacking them ! The girls transform , and quickly learn that the entire date was a plot by the Trix . They sent the fake invitation and kidnapped her to get her ring of Solaria ! However , when she did n't wear it , they sent Darcy disguised as Stella back to Alfea to find it . The Trix also reveal the real Stella trapped in magic energy rings and force Bloom into an ultimatum ; hand over the ring or Icy will kill Stella . In the end , Bloom decides Stella is more important , transforms out of fairy form and gives them the ring , while also beginning her role as the unofficial leader . 6 6 `` Missione a Torrenuvola '' / `` Mission at Cloudtower '' `` Secret Guardian '' 9 February 2004 ( 2004 - 02 - 09 ) 24 July 2004 After returning to Alfea , Bloom researches the Ring of Solaria , hoping to find out what made the Trix go to such lengths to get it . Meanwhile , the Trix use a spell on the ring , hoping to access an extremely powerful magic known as the Dragon Flame , only to have their spell blow up in their faces as the ring proves negative ! An infuriated Icy throws the ring away and plans to begin the search all over again . Back at Alfea , Bloom learns more on the ring of Solaria , but also learns about the Dragon Flame . Bloom then turns to Faragonda for answers , who tells her that the Dragon Flame was the energy of the Great Dragon , who created the magical universe and later rested on the planet Domino . That night , the Winx plan to infiltrate Cloud Tower to retrieve Stella 's ring ( since she ca n't transform without it ) . Using the same secret tunnel the Trix used earlier , the girls sneak into Cloudtower without a hitch while the Trix are out . After searching their room , Stella finds her ring , but the tunnel does n't reopen and the Winx are forced to find the main exit without getting caught . While exploring , the Winx stumble upon Cloudtower 's archive which contains history on every person in the Magic dimension . A curious Bloom spots a book with her name on it and tries to read more on her past , but quickly regrets it when it turns into a trap that alerts Headmistress Griffin ! The Winx try to make a hasty escape , but Griffin sends Bako monsters to scare them out ! After using their magic to fight the monsters , the Winx are led to a dead end . In a panic to destroy the last monster , Stella accidentally sets the room on fire ! As the Winx begin to suffocate , a mysterious voice guides Bloom to an exit , allowing them to leave Cloudtower . Though the ring was recovered , the Winx are busted since Griffin already called Faragonda hours ago . As punishment , Faragonda temporarily extracts all their powers . 7 7 `` A che servono gli amici ? '' / `` Friends in Need '' `` Grounded '' 11 February 2004 ( 2004 - 02 - 11 ) 31 July 2004 The Winx have lost all their magic as punishment for sneaking into Cloudtower , but to make matters worse , Griselda tasks them with cleaning the entire school without their magic ( or technology , much to Tecna 's dismay ) while the rest of the students and faculty go to a concert . Problems continue as Tecna struggles with no gadgets to help her , causing her to wear a bucket on her head and attempt to use a broom , while Musa , Stella and Bloom have a water fight , wasting their time , energy and supplies . In order to make the punishment lighter , the girls secretly invite the boys from Redfountain over after everyone has left , claiming to be throwing an all - night party . Meanwhile , the Trix use the opportunity to sneak into a near - empty Alfea to find the real source of the Dragon Flame . The boys arrive and instead learn they 'll be working as janitors , though they still play music as they work . Soon after , the Trix teleport to Alfea and summon the vacuums to guide them towards the Dragon Flame , while distracting the gang by summoning a monster . The Winx and specialists quickly meet their distraction , and while the boys try to fight with their weapons , their quickly knocked aside . The Winx , despite having no magic , manage to outsmart the beast by using floor cleaner . Unable to find the Dragon Flame , the Trix depart to Cloudtower , unseen by anyone while the Specialists head back to Redfountain . The next morning , Faragonda sees the damage and hears the story from the Winx and as a reward for defeating an adversary using only wits and resourcefulness , the Winx 's powers are returned to them . 8 8 `` La festa della rosa '' / `` A Friendship Sundered '' `` The Day of the Rose '' 13 February 2004 ( 2004 - 02 - 13 ) 7 August 2004 During the Rose Festival , both Bloom and Riven unwittingly fall into a trap by the Trix to divide the close relationship between the Specialists and the Winx . In the end , Riven thinks that Darcy has saved him in a racing crash and he blames Bloom for what happened then gets mad at his friends for believing Bloom over him and transfers out of the squad of Specialists along with Darcy . 9 9 `` Il tradimento di Riven '' / `` Betrayed ! '' `` Spelled '' 16 February 2004 ( 2004 - 02 - 16 ) 14 August 2004 There are hostilities between the Winx due to Stella 's behavior , and Musa 's feelings for Riven are strained . In a fight with the Trix , the possessor of the Dragon 's Flame is revealed to be Bloom . 10 10 `` La fiamma del drago '' / `` Bloom Tested '' `` Magical Reality Check '' 18 February 2004 ( 2004 - 02 - 18 ) 21 August 2004 It 's time for Bloom 's magical midterm test in a virtual reality machine . The Trix mess with the computer so they can enter it and test her to be sure of Bloom is indeed the one who possesses the Dragon Flame . 11 11 `` Il regno delle ninfe '' / `` The Monster and The Willow '' `` Junior League '' 20 February 2004 ( 2004 - 02 - 20 ) 28 August 2004 Flora experiments with her plants to study for her test . Stella ( who had her clothes torn apart by a plant ) and Tecna ( who was attacked by a plant ) tell Flora to move the plants . She moves them to Black - Mud Swamp . Flora seeks help from the Water Nymphs in finding a special plant . The Water Nymphs tell the Winx about a monster which has been terrorizing them and the Winx decide to fight it . 12 12 `` Miss Magix '' 23 February 2004 ( 2004 - 02 - 23 ) 4 September 2004 On the day before a big test , Stella enters a beauty contest . Lucy from Cloud Tower does too , with help from the Trix , who want to play a bad prank on Lucy by first making her pretty , sabotaging the performances of the other contestants , and then breaking the spell in front of everyone once she has earned the Miss Magix prize . In the end , Stella wins and kept her promise to Bloom , which was to study all night for the test the next morning . Although Stella makes a few mistakes but because she studied after the pageant , she passes . 13 13 `` La figlia del fuoco '' / `` A Great Secret Revealed '' `` Meant to Be '' 25 February 2004 ( 2004 - 02 - 25 ) 11 September 2004 Bloom returns to Earth during spring break . She discovers she can read people 's auras , and she casts her doubts on a pending business deal regarding her mother 's flower shop . A vision was unlocked while putting out a fire in her mother 's flower shop . She also discovers that Mike found her as a baby while tackling a fire , meaning Bloom 's not Mike and Vanessa 's biological daughter . 14 14 `` Il segreto di Bloom '' / `` Bloom 's Dark Secret '' `` Witch Trap '' 27 February 2004 ( 2004 - 02 - 27 ) 18 September 2004 Bloom 's curiosity about her past and magical powers begin to interfere with her confidence and she arranges to go to Cloud Tower with Brandon to seek answers . Bloom meets a kind witch named Mirta . 15 15 `` Voci dal passato '' / `` Honor Above All '' `` Pushing the Envelope '' 1 March 2004 ( 2004 - 03 - 01 ) 25 September 2004 A pending test by Professor Wizgiz worries the Winx Club . Bloom accidentally finds the answers to the test . 16 16 `` Il nemico nell'ombra '' / `` Cold Spell '' `` The Nightmare Monster '' 3 March 2004 ( 2004 - 03 - 03 ) 2 October 2004 In another attempt to harness the power of the Dragon 's Flame , the Trix send a nightmare monster to terrorise the dreams of the Winx . 17 17 `` Il segreto di Brandon '' / `` Secrets Within Secrets '' `` Royal Heartbreak '' 5 March 2004 ( 2004 - 03 - 05 ) 9 October 2004 During festivities at Redfountain , Bloom encounters Princess Diaspro , who claims she is betrothed to Brandon , whom she keeps calling Sky . Bloom finds out that Sky and Brandon switched identities , because `` Sky '' wanted to live a normal life for once . 18 18 `` Addio Magix ! '' / `` The Font of Dragon Fire '' `` Senior Witches Go to Earth '' 8 March 2004 ( 2004 - 03 - 08 ) 16 October 2004 Upset about the events at Redfountain , Bloom returns to Earth . The Trix take advantage of the situation and attack her on Earth . The witches reveal to Bloom that she is the surviving heir to planet Domino ( Sparks ) , and they steal the Dragon Fire from her . 19 19 `` Attacco ad Alfea '' / `` The Fall of Magix '' `` The Army of Decay '' 10 March 2004 ( 2004 - 03 - 10 ) 23 October 2004 Bloom returns to Alfea following the events on Earth . The Trix take control of Cloud Tower and summon the Army of Decay to take control of Magix . 20 20 `` La scomparsa di Bloom '' / `` Mission to Domino '' `` Sparks of Hope '' 12 March 2004 ( 2004 - 03 - 12 ) 30 October 2004 To counter the powerful magic possessed by the Trix , the Winx Club go to planet Domino hoping to find the Dragon 's Flame . Redfountain is attacked by the Army of Decay . 21 21 `` Trappola di ghiaccio '' / `` The Crown of Dreams '' `` The Frozen Palace '' 15 March 2004 ( 2004 - 03 - 15 ) 6 November 2004 In the ruins of Domino ( Sparks ) , the Winx are attacked during their exploration . In Magix , Redfountain is destroyed by the Trix . 22 22 `` Il ritorno di Riven '' / `` Storming Cloudtower '' `` Mission to Cloud Tower '' 17 March 2004 ( 2004 - 03 - 17 ) 13 November 2004 The Army of Decay forces the retreat of the population to Alfea . The Winx go to Cloud Tower in attempt to retrieve the power of the Dragon 's Flame from the Trix . Riven rejoins the Specialists . 23 23 `` Fuga da Torrenuvola '' / `` Power Play '' `` The Search for the Flame '' 19 March 2004 ( 2004 - 03 - 19 ) 20 November 2004 The Trix torment the Winx for being unable to find the power of the Dragon 's Flame on Domino ( Sparks ) . The cadre and staff of Cloud Tower escape to Alfea . 24 24 `` Il mistero del lago '' / `` The Witches ' Siege '' `` Battle for Alfea '' 22 March 2004 ( 2004 - 03 - 22 ) 27 November 2004 The Army of Darkness launches an attack on Alfea . Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice . 25 25 `` Il sonno di Magix '' / `` The Ultimate Challenge '' `` The Great Witch Invasion '' 24 March 2004 ( 2004 - 03 - 24 ) 4 December 2004 The first attack on Alfea fails . Bloom follows the spirit of her older - sister Daphne and regains her Dragon Fire powers . The Trix lead the Army of Decay in a final attack on Alfea . 26 26 `` Battaglia finale '' / `` The Witches ' Downfall '' `` Fire and Ice '' 26 March 2004 ( 2004 - 03 - 26 ) 11 December 2004 As the Army of Darkness approaching Alfea and the Trix seeking to take complete control of the Magix Dimension , the Winx , except Bloom and including Alfea 's students and teachers take action to fend off the Trix from completely destroying algae to the ground before the Trix use the powers of the Dragon . RC1 RC1 `` Attack of the Senior Witches '' N / A 22 May 2004 A clip show episode made by 4Kids Entertainment featuring scenes from episodes 18 , 19 and 20 where the Trix attack Alfea , serving as a sneak preview to the first season .
  Fact 0.0: The table lists episodes with columns for the overall number, the season number, the Italian title / RAI English title, the 4Kids English title, the Italian air date and the American air date.
  Fact 0.1: Episode 5, 'Appuntamento al buio', has the RAI English title and the 4Kids English title 'Date with Disaster'.
  Fact 0.2: Episode 5 aired in Italy on 6 February 2004 and in America on 17 July 2004.
  Fact 0.3: While the Winx are on kitchen duty, Stella is invited on a date with Prince Sky (Brandon) at the brand-new Black Lagoon restaurant.
  Fact 0.4: Stella also asks for help picking out an outfit.
  Fact 0.5: While selecting her attire, Stella decides not to wear the ring of Solaria and gives it to Bloom for safekeeping, believing she won't need her magic powers.
  Fact 0.6: The next morning, Stella starts acting completely differently, becoming irritable and refusing to say anything about the previous night.
  Fact 0.7: During classes, Bloom notices that Stella is absent and goes back to their dorm to check.
  Fact 0.8: Bloom finds that Stella has torn the room apart.
  Fact 0.9: An enraged Stella asks Bloom where her ring is, and eventually blasts her when she does not say.
  Fact 0.10: Stella then suddenly vanishes, leaving the other four to find Prince Sky at Redfountain for information.
  Fact 0.11: Prince Sky says he worked out all night and never wrote the invitation.
  Fact 0.12: The Winx decide to find the Black Lagoon.
  Fact 0.13: The Black Lagoon does not show up on Tecna's map.
  Fact 0.14: No one in the city seems to know where the Black Lagoon is.
  Fact 0.15: Just as Musa is ready to quit, a strange man gives the girls the exact location of the Black Lagoon.
  Fact 0.16: The girls find a beautiful restaurant on the edge of town.
  Fact 0.17: Flora finds it strange how the gorgeous tree feels dead.
  Fact 0.18: An illusion has been cast, revealing a run-down shack.
  Fact 0.19: The Winx find Stella inside the shack, and she begins attacking them.
  Fact 0.20: The girls transform and learn that the entire date was a plot by the Trix.
  Fact 0.21: The Trix sent the fake invitation and kidnapped Stella to get her ring of Solaria.
  Fact 0.22: Because Stella did not wear the ring, the Trix sent Darcy disguised as Stella back to Alfea to find it.
  Fact 0.23: The Trix reveal the real Stella trapped in magic energy rings.
  Fact 0.24: The Trix force Bloom into an ultimatum: hand over the ring or Icy will kill Stella.
  Fact 0.25: Bloom decides Stella is more important, transforms out of fairy form and gives the Trix the ring.
  Fact 0.26: Bloom begins her role as the unofficial leader.
  Fact 0.27: Episode 6, 'Missione a Torrenuvola', has the RAI English title 'Mission at Cloudtower' and the 4Kids English title 'Secret Guardian'.
  Fact 0.28: Episode 6 aired in Italy on 9 February 2004 and in America on 24 July 2004.
  Fact 0.29: After returning to Alfea, Bloom researches the Ring of Solaria, hoping to find out what made the Trix go to such lengths to get it.
  Fact 0.30: The Trix use a spell on the ring, hoping to access an extremely powerful magic known as the Dragon Flame.
  Fact 0.31: The Trix's spell blows up in their faces as the ring proves negative.
  Fact 0.32: An infuriated Icy throws the ring away and plans to begin the search all over again.
  Fact 0.33: Bloom learns more about the Ring of Solaria at Alfea.
  Fact 0.34: Bloom learns about the Dragon Flame at Alfea.
  Fact 0.35: Bloom turns to Faragonda for answers.
  Fact 0.36: Faragonda tells Bloom that the Dragon Flame was the energy of the Great Dragon.
  Fact 0.37: The Great Dragon created the magical universe.
  Fact 0.38: The Great Dragon later rested on the planet Domino.
  Fact 0.39: That night, the Winx plan to infiltrate Cloud Tower to retrieve Stella's ring, since she cannot transform without it.
  Fact 0.40: The Winx use the same secret tunnel the Trix used earlier.
  Fact 0.41: The Winx sneak into Cloudtower without a hitch while the Trix are out.
  Fact 0.42: After searching their room, Stella finds her ring.
  Fact 0.43: The tunnel does not reopen, so the Winx must find the main exit without getting caught.
  Fact 0.44: The Winx stumble upon Cloudtower's archive, which contains history on every person in the Magic dimension.
  Fact 0.45: Bloom spots a book with her name on it and tries to read more about her past.
  Fact 0.46: The book turns into a trap that alerts Headmistress Griffin.
  Fact 0.47: Griffin sends Bako monsters to scare the Winx out.
  Fact 0.48: After using their magic to fight the monsters, the Winx are led to a dead end.
  Fact 0.49: In a panic to destroy the last monster, Stella accidentally sets the room on fire.
  Fact 0.50: As the Winx begin to suffocate, a mysterious voice guides Bloom to an exit, allowing the Winx to leave Cloudtower.
  Fact 0.51: The Winx's ring was recovered.
  Fact 0.52: The Winx are busted since Griffin already called Faragonda hours ago.
  Fact 0.53: As punishment, Faragonda temporarily extracts all the Winx's powers.
  Fact 0.54: Episode 7, 'A che servono gli amici?', has the RAI English title 'Friends in Need' and the 4Kids English title 'Grounded'.
  Fact 0.55: Episode 7 aired in Italy on 11 February 2004 and in America on 31 July 2004.
  Fact 0.56: The Winx have lost all their magic as punishment for sneaking into Cloudtower.
  Fact 0.57: Griselda tasks the Winx with cleaning the entire school without their magic or technology.
  Fact 0.58: The rest of the students and faculty go to a concert while the Winx clean.
  Fact 0.59: Tecna struggles with no gadgets to help her, causing her to wear a bucket on her head and attempt to use a broom.
  Fact 0.60: Musa, Stella and Bloom have a water fight, wasting their time, energy and supplies.
  Fact 0.61: To make the punishment lighter, the girls secretly invite the boys from Redfountain over after everyone has left.
  Fact 0.62: The girls claim they are throwing an all-night party.
  Fact 0.63: The Trix use the opportunity to sneak into a near-empty Alfea to find the real source of the Dragon Flame.
  Fact 0.64: The boys arrive and learn they will be working as janitors.
  Fact 0.65: The boys still play music as they work.
  Fact 0.66: The Trix teleport to Alfea and summon the vacuums to guide them towards the Dragon Flame.
  Fact 0.67: The Trix distract the gang by summoning a monster.
  Fact 0.68: The Winx and the Specialists meet the distraction.
  Fact 0.69: The boys try to fight with their weapons but are quickly knocked aside.
  Fact 0.70: The Winx, despite having no magic, outsmart the beast by using floor cleaner.
  Fact 0.71: The Trix are unable to find the Dragon Flame and depart to Cloudtower, unseen by anyone.
  Fact 0.72: The Specialists head back to Redfountain.
  Fact 0.73: The next morning, Faragonda sees the damage and hears the story from the Winx.
  Fact 0.74: As a reward for defeating an adversary using only wits and resourcefulness, the Winx's powers are returned to them.
  Fact 0.75: Episode 8, 'La festa della rosa', has the RAI English title 'A Friendship Sundered' and the 4Kids English title 'The Day of the Rose'.
  Fact 0.76: Episode 8 aired in Italy on 13 February 2004 and in America on 7 August 2004.
  Fact 0.77: During the Rose Festival, Bloom and Riven unwittingly fall into a trap by the Trix.
  Fact 0.78: The Trix's trap is meant to divide the close relationship between the Specialists and the Winx.
  Fact 0.79: Riven thinks Darcy saved him in a racing crash.
  Fact 0.80: Riven blames Bloom for what happened in the racing crash.
  Fact 0.81: Riven gets mad at his friends for believing Bloom over him.
  Fact 0.82: Riven transfers out of the squad of Specialists along with Darcy.
  Fact 0.83: Episode 9, 'Il tradimento di Riven', has the RAI English title 'Betrayed!' and the 4Kids English title 'Spelled'.
  Fact 0.84: Episode 9 aired in Italy on 16 February 2004 and in America on 14 August 2004.
  Fact 0.85: There are hostilities between the Winx due to Stella's behavior.
  Fact 0.86: Musa's feelings for Riven are strained.
  Fact 0.87: In a fight with the Trix, the possessor of the Dragon's Flame is revealed to be Bloom.
  Fact 0.88: Episode 10, 'La fiamma del drago', has the RAI English title 'Bloom Tested' and the 4Kids English title 'Magical Reality Check'.
  Fact 0.89: Episode 10 aired in Italy on 18 February 2004 and in America on 21 August 2004.
  Fact 0.90: It is time for Bloom's magical midterm test in a virtual reality machine.
  Fact 0.91: The Trix mess with the computer so they can enter it.
  Fact 0.92: The Trix test Bloom to be sure she is indeed the one who possesses the Dragon Flame.
  Fact 0.93: Episode 11, 'Il regno delle ninfe', has the RAI English title 'The Monster and The Willow' and the 4Kids English title 'Junior League'.
  Fact 0.94: Episode 11 aired in Italy on 20 February 2004 and in America on 28 August 2004.
  Fact 0.95: Flora experiments with her plants to study for her test.
  Fact 0.96: Stella, whose clothes were torn apart by a plant, tells Flora to move the plants.
  Fact 0.97: Tecna, who was attacked by a plant, tells Flora to move the plants.
  Fact 0.98: Flora moves the plants to Black-Mud Swamp.
  Fact 0.99: Flora seeks help from the Water Nymphs in finding a special plant.
  Fact 0.100: The Water Nymphs tell the Winx about a monster that has been terrorizing them.
  Fact 0.101: The Winx decide to fight the monster.
  Fact 0.102: Episode 12, 'Miss Magix', aired in Italy on 23 February 2004 and in America on 4 September 2004.
  Fact 0.103: On the day before a big test, Stella enters a beauty contest.
  Fact 0.104: Lucy from Cloud Tower enters the beauty contest too, with help from the Trix.
  Fact 0.105: The Trix want to play a bad prank on Lucy by first making her pretty.
  Fact 0.106: The Trix plan to sabotage the performances of the other contestants.
  Fact 0.107: The Trix plan to break the spell on Lucy in front of everyone once she has earned the Miss Magix prize.
  Fact 0.108: In the end, Stella wins and keeps her promise to Bloom to study all night for the test the next morning.
  Fact 0.109: Stella makes a few mistakes on the test.
  Fact 0.110: Because Stella studied after the pageant, she passes the test.
  Fact 0.111: Episode 13, 'La figlia del fuoco', has the RAI English title 'A Great Secret Revealed' and the 4Kids English title 'Meant to Be'.
  Fact 0.112: Episode 13 aired in Italy on 25 February 2004 and in America on 11 September 2004.
  Fact 0.113: Bloom returns to Earth during spring break.
  Fact 0.114: Bloom discovers she can read people's auras.
  Fact 0.115: Bloom casts doubts on a pending business deal regarding her mother's flower shop.
  Fact 0.116: A vision was unlocked while Bloom was putting out a fire in her mother's flower shop.
  Fact 0.117: Bloom discovers that Mike found her as a baby while tackling a fire.
  Fact 0.118: Bloom is not Mike and Vanessa's biological daughter.
  Fact 0.119: Episode 14, 'Il segreto di Bloom', has the RAI English title 'Bloom's Dark Secret' and the 4Kids English title 'Witch Trap'.
  Fact 0.120: Episode 14 aired in Italy on 27 February 2004 and in America on 18 September 2004.
  Fact 0.121: Bloom's curiosity about her past and magical powers begins to interfere with her confidence.
  Fact 0.122: Bloom arranges to go to Cloud Tower with Brandon to seek answers.
  Fact 0.123: Bloom meets a kind witch named Mirta.
  Fact 0.124: Episode 15, 'Voci dal passato', has the RAI English title 'Honor Above All' and the 4Kids English title 'Pushing the Envelope'.
  Fact 0.125: Episode 15 aired in Italy on 1 March 2004 and in America on 25 September 2004.
  Fact 0.126: A pending test by Professor Wizgiz worries the Winx Club.
  Fact 0.127: Bloom accidentally finds the answers to the test.
  Fact 0.128: Episode 16, 'Il nemico nell'ombra', has the RAI English title 'Cold Spell' and the 4Kids English title 'The Nightmare Monster'.
  Fact 0.129: Episode 16 aired in Italy on 3 March 2004 and in America on 2 October 2004.
  Fact 0.130: In another attempt to harness the power of the Dragon's Flame, the Trix send a nightmare monster.
  Fact 0.131: The nightmare monster terrorizes the dreams of the Winx.
  Fact 0.132: Episode 17, 'Il segreto di Brandon', has the RAI English title 'Secrets Within Secrets' and the 4Kids English title 'Royal Heartbreak'.
  Fact 0.133: Episode 17 aired in Italy on 5 March 2004 and in America on 9 October 2004.
  Fact 0.134: During festivities at Redfountain, Bloom encounters Princess Diaspro.
  Fact 0.135: Princess Diaspro claims she is betrothed to Brandon, whom she keeps calling Sky.
  Fact 0.136: Bloom finds out that Sky and Brandon switched identities.
  Fact 0.137: Sky and Brandon switched identities because 'Sky' wanted to live a normal life for once.
  Fact 0.138: Episode 18, 'Addio Magix!', has the RAI English title 'The Font of Dragon Fire' and the 4Kids English title 'Senior Witches Go to Earth'.
  Fact 0.139: Episode 18 aired in Italy on 8 March 2004 and in America on 16 October 2004.
  Fact 0.140: Upset about the events at Redfountain, Bloom returns to Earth.
  Fact 0.141: The Trix take advantage of the situation and attack Bloom on Earth.
  Fact 0.142: The witches reveal to Bloom that she is the surviving heir to planet Domino (Sparks).
  Fact 0.143: The witches steal the Dragon Fire from Bloom.
  Fact 0.144: Episode 19, 'Attacco ad Alfea', has the RAI English title 'The Fall of Magix' and the 4Kids English title 'The Army of Decay'.
  Fact 0.145: Episode 19 aired in Italy on 10 March 2004 and in America on 23 October 2004.
  Fact 0.146: Bloom returns to Alfea following the events on Earth.
  Fact 0.147: The Trix take control of Cloud Tower.
  Fact 0.148: The Trix summon the Army of Decay to take control of Magix.
  Fact 0.149: Episode 20, 'La scomparsa di Bloom', has the RAI English title 'Mission to Domino' and the 4Kids English title 'Sparks of Hope'.
  Fact 0.150: Episode 20 aired in Italy on 12 March 2004 and in America on 30 October 2004.
  Fact 0.151: To counter the powerful magic possessed by the Trix, the Winx Club go to planet Domino.
  Fact 0.152: The Winx Club hope to find the Dragon's Flame on planet Domino.
  Fact 0.153: Redfountain is attacked by the Army of Decay.
  Fact 0.154: Episode 21, 'Trappola di ghiaccio', has the RAI English title 'The Crown of Dreams' and the 4Kids English title 'The Frozen Palace'.
  Fact 0.155: Episode 21 aired in Italy on 15 March 2004 and in America on 6 November 2004.
  Fact 0.156: In the ruins of Domino (Sparks), the Winx are attacked during their exploration.
  Fact 0.157: In Magix, the Trix destroy Redfountain.
  Fact 0.158: Episode 22, 'Il ritorno di Riven', has the RAI English title 'Storming Cloudtower' and the 4Kids English title 'Mission to Cloud Tower'.
  Fact 0.159: Episode 22 aired in Italy on 17 March 2004 and in America on 13 November 2004.
  Fact 0.160: The Army of Decay forces the retreat of the population to Alfea.
  Fact 0.161: The Winx go to Cloud Tower to retrieve the power of the Dragon's Flame from the Trix.
  Fact 0.162: Riven rejoins the Specialists.
  Fact 0.163: Episode 23, 'Fuga da Torrenuvola', has the RAI English title 'Power Play' and the 4Kids English title 'The Search for the Flame'.
  Fact 0.164: Episode 23 aired in Italy on 19 March 2004 and in America on 20 November 2004.
  Fact 0.165: The Trix torment the Winx for being unable to find the power of the Dragon's Flame on Domino (Sparks).
  Fact 0.166: The cadre and staff of Cloud Tower escape to Alfea.
  Fact 0.167: Episode 24, 'Il mistero del lago', has the RAI English title 'The Witches' Siege' and the 4Kids English title 'Battle for Alfea'.
  Fact 0.168: Episode 24 aired in Italy on 22 March 2004 and in America on 27 November 2004.
  Fact 0.169: The Army of Darkness launches an attack on Alfea.
  Fact 0.170: Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice.
  Fact 0.171: Episode 25, 'Il sonno di Magix', has the RAI English title 'The Ultimate Challenge' and the 4Kids English title 'The Great Witch Invasion'.
  Fact 0.172: Episode 25 aired in Italy on 24 March 2004 and in America on 4 December 2004.
  Fact 0.173: The first attack on Alfea fails.
  Fact 0.174: Bloom follows the spirit of her older sister Daphne.
  Fact 0.175: Bloom regains her Dragon Fire powers.
  Fact 0.176: The Trix lead the Army of Decay in a final attack on Alfea.
  Fact 0.177: Episode 26, 'Battaglia finale', has the RAI English title 'The Witches' Downfall' and the 4Kids English title 'Fire and Ice'.
  Fact 0.178: Episode 26 aired in Italy on 26 March 2004 and in America on 11 December 2004.
  Fact 0.179: The Army of Darkness approaches Alfea.
  Fact 0.180: The Trix seek to take complete control of the Magix Dimension.
  Fact 0.181: The Winx, except Bloom, take action to fend off the Trix.
  Fact 0.182: Alfea's students and teachers take action to fend off the Trix.
  Fact 0.183: They fend off the Trix to keep the Trix from completely destroying algae to the ground before the Trix use the powers of the Dragon.
  Fact 0.184: RC1 is the Italian title and the RAI English title of the next episode.
  Fact 0.185: The 4Kids English title of RC1 is 'Attack of the Senior Witches'.
  Fact 0.186: RC1 has no Italian air date.
  Fact 0.187: RC1 aired in America on 22 May 2004.
  Fact 0.188: RC1 is a clip show episode made by 4Kids Entertainment.
  Fact 0.189: RC1 features scenes from episodes 18, 19 and 20.
  Fact 0.190: The scenes in RC1 show the Trix attacking Alfea.
  Fact 0.191: RC1 serves as a sneak preview to the first season.

Retrieved items:
<item 1>
Winx Club (season 1)
A vision was unlocked while putting out a fire in her mother 's flower shop . She also discovers that Mike found her as a baby while tackling a fire , meaning
Bloom 's not Mike and Vanessa 's biological daughter . 14 14 `` Il segreto di Bloom '' / `` Bloom 's Dark Secret '' `` Witch Trap '' 27 February 2004 ( 2004 -
02 - 27 ) 18 September 2004 Bloom 's curiosity about her past and magical powers begin to interfere with her confidence and she arranges to go to Cloud Tower
with Brandon to seek answers . Bloom meets a kind witch named Mirta . 15 15 `` Voci dal passato '' / `` Honor Above All '' `` Pushing the Envelope '' 1 March
2004 ( 2004 - 03 - 01 ) 25 September 2004 A pending test by Professor Wizgiz worries the Winx Club . Bloom accidentally finds the answers to the test .
</item 1>

<item 2>
Winx Club (season 1)
Bloom reveals her real name . When the girls are caught sneaking back into school , Bloom confesses her real name to Headmistress Faragonda and discipline head
Griselda , but Faragonda forgives her transgression and lets her attend the school . The girls agree on Bloom 's name for their group : The Winx . `` L'anello
di Stella '' / `` Alfea College for Fairies '' `` Save the First Dance '' 2 February 2004 ( 2004 - 02 - 02 ) 3 July 2004 Alfea and the neighboring boys school ,
Red Fountain , prepare for a ball to begin the school year . However , Headmistress Griffon of Cloudtower plans to spoil the ball as revenge for being excluded
. She picks The Trix 's suggestion of replacing the magic egg gifts with snake - rat eggs . While Bloom prepares her dress for the ball , she spots the Trix
casting a spell on the eggs , so she tells her friends , and they reverse the spell in time for the ball .
</item 2>

<item 3>
Winx Club (season 1)
The girls transform , and quickly learn that the entire date was a plot by the Trix . They sent the fake invitation and kidnapped her to get her ring of Solaria
! However , when she did n't wear it , they sent Darcy disguised as Stella back to Alfea to find it . The Trix also reveal the real Stella trapped in magic
energy rings and force Bloom into an ultimatum ; hand over the ring or Icy will kill Stella . In the end , Bloom decides Stella is more important , transforms
out of fairy form and gives them the ring , while also beginning her role as the unofficial leader . 6 6 `` Missione a Torrenuvola '' / `` Mission at Cloudtower
'' `` Secret Guardian '' 9 February 2004 ( 2004 - 02 - 09 ) 24 July 2004 After returning to Alfea , Bloom researches the Ring of Solaria , hoping to find out
what made the Trix go to such lengths to get it .
</item 3>

<item 4>
Winx Club (season 1)
12 12 `` Miss Magix '' 23 February 2004 ( 2004 - 02 - 23 ) 4 September 2004 On the day before a big test , Stella enters a beauty contest . Lucy from Cloud
Tower does too , with help from the Trix , who want to play a bad prank on Lucy by first making her pretty , sabotaging the performances of the other
contestants , and then breaking the spell in front of everyone once she has earned the Miss Magix prize . In the end , Stella wins and kept her promise to Bloom
, which was to study all night for the test the next morning . Although Stella makes a few mistakes but because she studied after the pageant , she passes . 13
13 `` La figlia del fuoco '' / `` A Great Secret Revealed '' `` Meant to Be '' 25 February 2004 ( 2004 - 02 - 25 ) 11 September 2004 Bloom returns to Earth
during spring break . She discovers she can read people 's auras , and she casts her doubts on a pending business deal regarding her mother 's flower shop .
</item 4>

<item 5>
Winx Club (season 1)
Stella and Bloom call in the Specialists , a group of boys from Magix at Red Fountain , a school for boys , who capture the troll and defeat Knut . Sky ,
Brandon , Timmy , and Riven . The next morning , Bloom has agreed to go to Alfea . `` Benvenuti a Magix ! '' / `` Welcome to Magix ! '' `` More Than High School
'' 30 January 2004 ( 2004 - 01 - 30 ) 26 June 2004 Bloom arrives at Alfea , under the name Princess Varanda of Callisto , a student who had declined her
admission . She is introduced to her apartment mates , Musa , Tecna , and Flora . The girls then go for a day out in Magix City . While calling her parents ,
she spots Knut spying on her friends , and follows him . She learns that Knut is working for the Trix : three witches from the school of Cloud Tower named Icy ,
Darcy , and Stormy . After pitifully trying to defend herself , Bloom is captured by the Trix , but the other girls rescue her .
</item 5>

<item 6>
Winx Club (season 1)
10 10 `` La fiamma del drago '' / `` Bloom Tested '' `` Magical Reality Check '' 18 February 2004 ( 2004 - 02 - 18 ) 21 August 2004 It 's time for Bloom 's
magical midterm test in a virtual reality machine . The Trix mess with the computer so they can enter it and test her to be sure of Bloom is indeed the one who
possesses the Dragon Flame . 11 11 `` Il regno delle ninfe '' / `` The Monster and The Willow '' `` Junior League '' 20 February 2004 ( 2004 - 02 - 20 ) 28
August 2004 Flora experiments with her plants to study for her test . Stella ( who had her clothes torn apart by a plant ) and Tecna ( who was attacked by a
plant ) tell Flora to move the plants . She moves them to Black - Mud Swamp . Flora seeks help from the Water Nymphs in finding a special plant . The Water
Nymphs tell the Winx about a monster which has been terrorizing them and the Winx decide to fight it .
</item 6>

<item 7>
List of Marvel Comics characters: B
It is unknown how long she remained in that state , and whether she retained or lost her mutant abilities after the M - Day . Bloom 's legacy however , was to
leave a lasting impression upon Emma that baseline humans ( and even non-telepathic mutants ) were little more than `` soulless meat puppets '' , who existed
for the sole purpose of the amusement of those capable of controlling them . The Emma Frost comic series ends with an ambulance carrying the comatose Astrid
into the distance ; with Emma staring on , while casually listening to the background thoughts of others in attendance , and thinking that Astrid was right
about all non-telepaths after all . Had the series continued , it was this event that would have eventually set in motion the events that would see Emma rise to
power as both the head of Frost Industries , and as White Queen of the Hellfire club . Astrid Bloom is a mutant with various telepathic abilities . She can read
minds and project her thoughts into the minds of others .
</item 7>

<item 8>
Winx Club (season 1)
Bloom is guided to Lake Fortress of Light / Roccaluce by a mysterious voice . 25 25 `` Il sonno di Magix '' / `` The Ultimate Challenge '' `` The Great Witch
Invasion '' 24 March 2004 ( 2004 - 03 - 24 ) 4 December 2004 The first attack on Alfea fails . Bloom follows the spirit of her older - sister Daphne and regains
her Dragon Fire powers . The Trix lead the Army of Decay in a final attack on Alfea . 26 26 `` Battaglia finale '' / `` The Witches ' Downfall '' `` Fire and
Ice '' 26 March 2004 ( 2004 - 03 - 26 ) 11 December 2004 As the Army of Darkness approaching Alfea and the Trix seeking to take complete control of the Magix
Dimension , the Winx , except Bloom and including Alfea 's students and teachers take action to fend off the Trix from completely destroying algae to the ground
before the Trix use the powers of the Dragon .
</item 8>

<item 9>
Winx Club (season 1)
Bloom accidentally finds the answers to the test . 16 16 `` Il nemico nell'ombra '' / `` Cold Spell '' `` The Nightmare Monster '' 3 March 2004 ( 2004 - 03 - 03
) 2 October 2004 In another attempt to harness the power of the Dragon 's Flame , the Trix send a nightmare monster to terrorise the dreams of the Winx . 17 17
`` Il segreto di Brandon '' / `` Secrets Within Secrets '' `` Royal Heartbreak '' 5 March 2004 ( 2004 - 03 - 05 ) 9 October 2004 During festivities at
Redfountain , Bloom encounters Princess Diaspro , who claims she is betrothed to Brandon , whom she keeps calling Sky . Bloom finds out that Sky and Brandon
switched identities , because `` Sky '' wanted to live a normal life for once . 18 18 `` Addio Magix ! ''
</item 9>

<item 10>
Winx Club (season 1)
During classes , Bloom notices that Stella is absent and goes back to their dorm to check , only to find Stella has torn the room apart ! An enraged Stella
begins asks Bloom where her ring is , and eventually blasts her when she does n't say . Stella then suddenly vanishes , leaving the other four to find Prince
Sky at Redfountain for information . To their shock , Sky says he worked out all night and he never wrote the invitation . The Winx then decide to find the
Black Lagoon , only it does n't show up on Tecna 's map , and no one in the city seems to know where it is . Just as Musa is ready to quit , a strange man gives
them the exact location . The girls find a beautiful restaurant on the edge of town , though Flora finds it strange how the gorgeous tree feels dead . She
quickly reveals that an illusion has been cast ; revealing a run - down shack . The Winx venture inside and find Stella who begins attacking them ! The girls
transform , and quickly learn that the entire date was a plot by the Trix .
</item 10>
=== END ITEM id=0bee757f6d93d612 ===

=== ITEM id=7e075ba458d2426d ===
Gold sentences and facts:
Sentence 0: Edward Benjamin Britten, Baron Britten {'1': ", '2': ", '3': ", '4': "} (22 November 1913 – 4 December 1976) was an English composer, conductor and pianist.
  Fact 0.0: Edward Benjamin Britten, Baron Britten, lived from 22 November 1913 to 4 December 1976.
  Fact 0.1: Edward Benjamin Britten, Baron Britten, was an English composer.
  Fact 0.2: Edward Benjamin Britten, Baron Britten, was an English conductor.
  Fact 0.3: Edward Benjamin Britten, Baron Britten, was an English pianist.
Sentence 1: Béla Viktor János Bartók ( ; ] ; 25 March 1881 – 26 September 1945) was a Hungarian composer, pianist and an ethnomusicologist.
  Fact 1.0: Béla Viktor János Bartók lived from 25 March 1881 to 26 September 1945.
  Fact 1.1: Béla Viktor János Bartók was a Hungarian composer.
  Fact 1.2: Béla Viktor János Bartók was a Hungarian pianist.
  Fact 1.3: Béla Viktor János Bartók was a Hungarian ethnomusicologist.

Retrieved items:
<item 1>
List of string quartets by Béla Bartók
The Hungarian composer Béla Bartók wrote six string quartets, each for the usual forces of two violins, viola and cello.

 Notable composers who have been influenced by them include Benjamin Britten, particularly in the Sonata in C for Cello and Piano (; ), Elliott Carter, who
refers in the opening of his own First String Quartet to Bartók’s Sixth Quartet , Chen Yi , Edison Denisov, whose Second Quartet is closely related to Bartók’s
Fifth Quartet , Franco Donatoni, who was deeply impressed when he heard a broadcast of Bartók's Fourth Quartet , Robert Fripp, who mentions them as an influence
upon King Crimson , Miloslav Ištvan , György Kurtág, whose Opp.
</item 1>

<item 2>
Palace of Music (Miskolc)
The Palace of Music ("Zenepalota") is a building in Bartók square, Miskolc, Hungary.

 It is the building of the Béla Bartók Secondary School and the Béla Bartók Music Institute (a faculty of the University of Miskolc.)

 The Palace was designed by Gyula Waelder in Neo-baroque style and was built between 1926 and 1927.

 The construction was financed from USA loans, just like that of the Hotel Palace in Lillafüred and the Market Hall on Búza tér.
</item 2>

<item 3>
List of string quartets by Béla Bartók
1 and 28 both owe a great deal to Bartók's quartets (; ), György Ligeti, whose two string quartets both owe a great deal to Bartók’s quartets (; ), Bruno
Maderna , George Perle, who credits the Bartók Fourth and Fifth Quartets as precedents for his use of arrays of chords related to one another by different types
of symmetry , Walter Piston (; ), Kim Dzmitrïyevich Tsesakow , Wilfried Westerlinck , Stefan Wolpe, who explained in a public lecture how he had derived ideas
from Bartók’s Fourth Quartet , and Xu Yongsan .
</item 3>

<item 4>
Roma Symphony (Bizet)
The Symphony in C "Roma" is the second of Georges Bizet's symphonies.

 Unlike his first symphony, also in C major, which was written quickly at the age of 17, "Roma" was written over an eleven-year span, between the ages of 22 and
33 (he died at age 36).

 Bizet was never fully satisfied with it, subjecting it to a number of revisions, but died before finishing his definitive version.

 All four movements were performed in his lifetime, but never all on the same occasion.

 The full symphony in its latest revision was premiered in 1875, after his death.

 It is perhaps because of Bizet's dissatisfaction that the work is often said to be "unfinished".

 However, in the form in which it exists today, it is a complete work and is fully scored.

 It has been recorded a number of times but is not often heard on the concert platform.
</item 4>

<item 5>
Zorian Quartet
The Zorian Quartet was an English all-female string quartet ensemble.

 It was founded in 1942 by and named after violinist Olive Zorian.

 It gave the premiere performances of, and made the first recordings of, several compositions for string quartet by English composers, including Benjamin
Britten and Michael Tippett.

 It also gave the premiere English performances of quartets by Ernest Bloch and Béla Bartók.
</item 5>

<item 6>
Suite, Op. 14 (Bartók)
The Suite, Op. 14, Sz.

 62, BB 70 is a piece for solo piano written by Béla Bartók.

 It was written in February 1916, published in 1918, and debuted by the composer on April 21, 1919, in Budapest.

 The Suite is one of Bartók's most significant works for piano, only comparable with his 1926 Piano Sonata.

 Though much of Bartók's work makes frequent use of Eastern European folk music, this suite is one of the few pieces without melodies of folk origin.

 However, Romanian, Arabic, and North African rhythmic influences can still be found in some movements.

 Originally intending the suite to be a five-movement work, Bartók later decided against the idea and discarded the second movement, the "Andante", which was
published only posthumously in the October 1955 issue of "Új Zenei Szemle" (New Musical Review).
</item 6>

<item 7>
List of compositions by Béla Bartók
This aspires to be a complete list of compositions by Béla Bartók.

 The catalogue numbering by András Szőllősy (Sz.)

, László Somfai (BB.)

 and Denijs Dille (DD.)

 are provided, as well as Bartók's own opus numbers.

 Note that Bartók started three times anew with opus numbers, here indicated with "(list 1)", "(list 2)" and "(list 3)" respectively.

 The pieces from the third listing are by far best known; opus lists 1 and 2 are early works.

 The year of composition and instrumentation (including voice) are included.

 See the main article on Béla Bartók for more details.
</item 7>

<item 8>
Benjamin Britten
Edward Benjamin Britten, Baron Britten {'1': ", '2': ", '3': ", '4': "} (22 November 1913 – 4 December 1976) was an English composer, conductor and pianist.

 He was a central figure of 20th-century British classical music, with a range of works including opera, other vocal music, orchestral and chamber pieces.

 His best-known works include the opera "Peter Grimes" (1945), the "War Requiem" (1962) and the orchestral showpiece "The Young Person's Guide to the Orchestra"
(1945).
</item 8>

<item 9>
Symphony in C (Bizet)
Soon thereafter, Bizet's first British biographer Douglas Charles Parker (1885–1970) showed the manuscript to the conductor Felix Weingartner, who led the first
performance in Basel, Switzerland, on 26 February 1935.
</item 9>

<item 10>
Béla Bartók
Béla Viktor János Bartók ( ; ] ; 25 March 1881 – 26 September 1945) was a Hungarian composer, pianist and an ethnomusicologist.

 He is considered one of the most important composers of the 20th century; he and Liszt are regarded as Hungary's greatest composers .

 Through his collection and analytical study of folk music, he was one of the founders of comparative musicology, which later became ethnomusicology.
</item 10>

<item 11>
String Quartet No. 6 (Bartók)
Due to the difficulties of the war, communication between Bartók and Székely was difficult, and the quartet was not premiered until 20 January 1941, when the
Kolisch Quartet, to whom the work is dedicated, gave its premiere at the Town Hall in New York City.
</item 11>

<item 12>
Bernhard Bötel
Bernhard Bötel (1883–1953) was a German operatic tenor and actor who had an active career in Germany and Austria during the first half of the 20th century.

 He made recordings for several record labels during the early years of the recording industry, including His Master's Voice, Odeon Records, Polydor Records,
Tri-Ergon, and Vox Records.

 On the stage he sang a variety of roles in operas and operettas from leading parts to comprimario roles.
</item 12>

<item 13>
The Barbarian (song)
"The Barbarian" is the opening track on the eponymous debut album of British progressive rock band Emerson, Lake & Palmer, released in 1970.

 The song is instrumental, and it is the shortest song on the album (4:27).

 Although the composition of "The Barbarian" was attributed to the three band members, it is an arrangement for rock band of Béla Bartók’s 1911 piano piece
"Allegro barbaro".

 Although the original piece is for piano only, the band arranged the song for organ, bass, and drums too.

 The music of the song is aggressive with a hard rock influence.

 Greg Lake used a fuzz box to give his bass a fuller, guitar-like sound.

 The band members didn't give credit to Bartók, thinking that the label would arrange the matter.

 Bartók's family sued ELP for copyright infringement, but eventually, the band gave the credit to Bartók too.

 The song was never included in a compilation album of the band until the album "The Essential Emerson, Lake & Palmer".
</item 13>

<item 14>
Béla Bartók Music High School
Béla Bartók Music High School (Bartók Béla Zeneművészeti Szakközépiskola) is situated in the Palace of Music (Zenepalota) in Bartók square Miskolc, Hungary.

It is a famous Music school named after the famous Hungarian composer Béla Bartók.

It was founded in 1966.
</item 14>

<item 15>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 15>

<item 16>
Tales of Budapest
Tales Of Budapest (Hungarian: "Pesti mese" ) is a 1937 Hungarian comedy film directed by Béla Gaál.
</item 16>

<item 17>
String Quartet No. 6 (Bartók)
The String Quartet No. 6, Sz.

 114, BB 119, was the final string quartet that Béla Bartók wrote before his death.

 It was begun in August 1939 in Saanen, Switzerland, where Bartók was a guest of his patron, the conductor Paul Sacher.

 Shortly after he completed the Divertimento for String Orchestra on the 17th, he started on a commission for his friend, the violinist Zoltán Székely.

 Székely was acting as intermediary for the "New Hungarian Quartet", who had given the Budapest premiere of the String Quartet No. 5.

 With the outbreak of World War II and his mother's illness, Bartók returned to Budapest, where the quartet was finished in November.

 After his mother's death, Bartók decided to leave with his family for the United States.
</item 17>

<item 18>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 18>

<item 19>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 19>

<item 20>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 20>
=== END ITEM id=7e075ba458d2426d ===
