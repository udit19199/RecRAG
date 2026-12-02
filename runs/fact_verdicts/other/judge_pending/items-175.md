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

=== ITEM id=5379196307951b9d ===
Gold sentences and facts:
Sentence 0: The trade winds are the prevailing pattern of easterly surface winds found in the tropics , within the lower portion of the Earth 's atmosphere , in the lower section of the troposphere near the Earth 's equator . The trade winds blow predominantly from the northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere , strengthening during the winter and when the Arctic oscillation is in its warm phase . Trade winds have been used by captains of sailing ships to cross the world 's oceans for centuries , and enabled European empire expansion into the Americas and trade routes to become established across the Atlantic and Pacific oceans .
  Fact 0.0: Trade winds are the prevailing pattern of easterly surface winds found in the tropics.
  Fact 0.1: Trade winds are found within the lower portion of the Earth's atmosphere.
  Fact 0.2: Trade winds are found in the lower section of the troposphere near the Earth's equator.
  Fact 0.3: Trade winds blow predominantly from the northeast in the Northern Hemisphere.
  Fact 0.4: Trade winds blow predominantly from the southeast in the Southern Hemisphere.
  Fact 0.5: Trade winds strengthen during the winter.
  Fact 0.6: Trade winds strengthen when the Arctic oscillation is in its warm phase.
  Fact 0.7: Trade winds have been used by captains of sailing ships to cross the world's oceans for centuries.
  Fact 0.8: Trade winds enabled European empire expansion into the Americas.
  Fact 0.9: Trade winds enabled trade routes to become established across the Atlantic and Pacific oceans.

Retrieved items:
<item 1>
Trade winds
The subsident ( sinking ) air is relatively dry because as it descends , the temperature increases , but the absolute humidity remains constant , which lowers
the relative humidity of the air mass . This warm , dry air is known as a superior air mass and normally resides above a maritime tropical ( warm and moist )
air mass . An increase of temperature with height is known as a temperature inversion . When it occurs within a trade wind regime , it is known as a trade wind
inversion . The surface air that flows from these subtropical high - pressure belts toward the Equator is deflected toward the west in both hemispheres by the
Coriolis effect . These winds blow predominantly from the northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere . Because winds
are named for the direction from which the wind is blowing , these winds are called the northeasterly trade winds in the Northern Hemisphere and the
southeasterly trade winds in the Southern Hemisphere . The trade winds of both hemispheres meet at the doldrums . As they blow across tropical regions , air
masses heat up over lower latitudes due to more direct sunlight .
</item 1>

<item 2>
Trade winds
Encyclopedia of world climatology . Springer . p. 128 . ISBN 978 - 1 - 4020 - 3264 - 6 . Retrieved 2009 - 11 - 09 . Jump up ^ Bob Rauber ( 2009 - 05 - 22 ) . ``
Research - The Rain in Cumulus over the Ocean Campaign '' . Retrieved 2009 - 11 - 08 . Jump up ^ James P. Terry ( 2007 ) . Tropical cyclones : climatology and
impacts in the South Pacific . Springer . p. 8 . ISBN 978 - 0 - 387 - 71542 - 1 . Retrieved 2009 - 11 - 08 . Jump up ^ G.E. Pieter & F. Augustinus . `` The
influence of the trade winds on the coastal development of the Guianas at various scale levels : a synthesis '' . Marine Geology. 208 ( 2 - 4 ) : 145 -- 151 .
Bibcode : 2004MGeol. 208 ... 145A .
</item 2>

<item 3>
Trade winds
`` trade winds '' . Glossary of Meteorology . American Meteorological Society . Archived from the original on 2008 - 12 - 11 . Retrieved 2008 - 09 - 08 . Jump
up ^ Ralph Stockman Tarr and Frank Morton McMurry ( 1909 ). Advanced geography . W.W. Shannon , State Printing , pp. 246 . Retrieved on 2009 - 04 - 15 . Jump up
^ JetStream ( 2008 ) . `` How to read weather maps '' . National Weather Service . Retrieved 2007 - 05 - 16 . Jump up ^ Glossary of Meteorology ( June 2000 ) .
`` Tropical air '' . American Meteorological Society . Retrieved 2009 - 10 - 28 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Trade air '' . American
Meteorological Society . Retrieved 2009 - 10 - 28 . Jump up ^ John E. Oliver ( 2005 ) . Encyclopedia of world climatology . Springer .
</item 3>

<item 4>
Trade winds
ISBN 978 - 1 - 4437 - 2300 - 8 . Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Doldrums '' . American Meteorological Society .
Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Intertropical Convergence Zone '' . American Meteorological Society . Retrieved
2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Monsoon Trough '' . American Meteorological Society . Archived from the original on 2009 -
06 - 17 . Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Superior air '' . American Meteorological Society . Retrieved 2009 -
10 - 28 . Jump up ^ Glossary of Meteorology ( 2009 ) . `` trade winds '' . Glossary of Meteorology .
</item 4>

<item 5>
Trade winds
Those that develop over land ( continental ) are drier and hotter than those that develop over oceans ( maritime ) , and travel northward on the western
periphery of the subtropical ridge . Maritime tropical air masses are sometimes referred to as trade air masses . The one region of the Earth which has an
absence of trade winds is the north Indian ocean . Weather effects ( edit ) Clouds which form above regions within trade wind regimes are typically composed of
cumulus which extend no more than 4 kilometres ( 13,000 ft ) in height , and are capped from being taller by the trade wind inversion . Trade winds originate
more from the direction of the poles ( northeast in the Northern Hemisphere , southeast in the Southern Hemisphere ) during the cold season , and are stronger
in the winter than the summer . As an example , the windy season in the Guianas , which lie at low latitudes in South America , occurs between January and April
. When the phase of the Arctic oscillation ( AO ) is warm , trade winds are stronger within the tropics . The cold phase of the AO leads to weaker trade winds .
</item 5>

<item 6>
Trade winds
Trade winds - wikipedia Trade winds Jump to : navigation , search This article is about the weather phenomenon . For other uses , see Tradewind . The westerlies
( blue arrows ) and trade winds ( yellow and brown arrows ) The trade winds are the prevailing pattern of easterly surface winds found in the tropics , within
the lower portion of the Earth 's atmosphere , in the lower section of the troposphere near the Earth 's equator . The trade winds blow predominantly from the
northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere , strengthening during the winter and when the Arctic oscillation is in
its warm phase . Trade winds have been used by captains of sailing ships to cross the world 's oceans for centuries , and enabled European empire expansion into
the Americas and trade routes to become established across the Atlantic and Pacific oceans . In meteorology , the trade winds act as the steering flow for
tropical storms that form over the Atlantic , Pacific , and southern Indian Oceans and make landfall in North America , Southeast Asia , and Madagascar and
eastern Africa , respectively . Trade winds also transport African dust westward across the Atlantic Ocean into the Caribbean Sea , as well as portions of
southeastern North America .
</item 6>

<item 7>
Trade winds
Between 1847 and 1849 , Matthew Fontaine Maury collected enough information to create wind and current charts for the world 's oceans . Cause ( edit ) 3D map
showing Hadley cells in relationship to trade winds on the surface . See also : Air mass , Hadley cell , Humidity , Intertropical Convergence Zone , Monsoon ,
Monsoon trough , Near - equatorial trough , and Prevailing winds As part of the Hadley cell circulation , surface air flows toward the equator while the flow
aloft is towards the poles . A low - pressure area of calm , light variable winds near the equator is known as the doldrums , near - equatorial trough ,
intertropical front , or the Intertropical Convergence Zone . When located within a monsoon region , this zone of low pressure and wind convergence is also
known as the monsoon trough . Around 30 ° in both hemispheres , air begins to descend toward the surface in subtropical high - pressure belts known as
subtropical ridges .
</item 7>

<item 8>
Trade winds
See also ( edit ) Intertropical Convergence Zone Winds in the Age of Sail Westerly wind burst Volta do mar References ( edit ) Jump up ^ Carol G. Braham ; Enid
Pearsons ; Deborah M. Posner ; Georgia S. Maas & Richard Goodman ( 2001 ) . Random House Webster 's College Dictionary ( second ed . ) . Random House . p. 1385
. ISBN 0 - 375 - 42560 - 8 . Jump up ^ Hermann R. Muelder ( 2007 ) . Years of This Land - A Geographical History of the United States . Read Books . p. 38 .
ISBN 978 - 1 - 4067 - 7740 - 6 . Retrieved 2009 - 11 - 09 . ^ Jump up to : Derek Hayes ( 2001 ) . Historical atlas of the North Pacific Ocean : maps of
discovery and scientific exploration , 1500 - 2000 . Douglas & McIntyre . p. 18 . ISBN 978 - 1 - 55054 - 865 - 5 .
</item 8>

<item 9>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 9>

<item 10>
Trade winds
Shallow cumulus clouds are seen within trade wind regimes , and are capped from becoming taller by a trade wind inversion , which is caused by descending air
aloft from within the subtropical ridge . The weaker the trade winds become , the more rainfall can be expected in the neighboring landmasses . Contents ( hide
) 1 History 2 Cause 3 Weather effects 4 See also 5 References History ( edit ) A Spanish galleon See also : Age of Discovery , Volta do Mar , and Age of sail
The term trade winds originally derives from the early fourteenth century late Middle English word ' trade , ' meaning `` path '' or `` track . '' The
Portuguese recognized the importance of the trade winds ( then the Volta do mar , meaning in Portuguese `` turn of the sea '' but also `` return from the sea ''
) in navigation in both the north and south Atlantic ocean as early as the 15th century . From West Africa , the Portuguese had to sail away from continental
Portugal , that is , to west and northwest . They could then turn northeast , to the area around the Azores islands , and finally east to mainland Europe .
</item 10>
=== END ITEM id=5379196307951b9d ===

=== ITEM id=f1470977e811926c ===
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
In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale .
Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order
to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more
current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with
as much force or timeliness as regular crime . Strategy and Tactical repertoires ( edit ) Use of New information communication technologies ( ICTs ) ( edit )
New media , such as the Internet and email , have been used by Animal Rights Movement actors and countermovement actors in a variety of capacities . Radical
factions in the movement rely on websites , blogs , podcasts , videos , and online forums to engage in vegan outreach and other mobilization efforts and build
alliances , thus overcoming exclusion by dominant factions . The use of Internet has allowed the animal rights movement to spread transnationally .
</item 1>

<item 2>
Animal rights movement
John Lewis , a Deputy Assistant Director for Counterterrorism at the FBI , stated in a 60 Minutes interview that these groups `` have caused over $100 million
worth of damage nationwide '' , and that `` there are more than 150 investigations of eco-terrorist crimes underway '' . `` Animal Enterprise Terrorism Act '' ,
the legislation which allows federal authorities to `` help prevent , better investigate , and prosecute individuals who seek to halt biomedical research
through acts of intimidation , harassment , and violence '' was adopted in the USA in 2006 . It has also been described as having ' a chilling effect ' on free
speech . Inter-movement activity ( edit ) Radical animal rights factions address injustices against a variety of groups , therein emphasizing a connection
between discrimination against humans and discrimination against nonhuman animals . An intersectional orientation is seen online , on websites and social media
, and also in offline activity . In Turkey , animal rights groups commonly join other social movements by aligning with online and offline campaigns . In
Istanbul 's 2013 Gezi Park protests , which began as an environmental movement against urban development efforts , various social movement groups participated .
</item 2>

<item 3>
The modern animal-rights movement emerged in Britain in the early 1970s, building on influences including Upton Sinclair, Henry Salt, and vegan communities.
Oxford philosophy students Rosalind and Stanley Godlovitch, John Harris, and others argued for animals’ moral rights rather than mere kindness. Brigid Brophy’s
1965 critique of animal exploitation helped inspire them; Richard Ryder coined “speciesism” in 1970. Their influential 1972 book, *Animals, Men and
</item 3>

<item 4>
Animal rights movement
ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 015 - 9593 - 4 . ^ Jump up to : Wrenn , Corey Lee ( 2014 - 04 - 01 ) . `` Abolition Then and Now : Tactical
Comparisons Between the Human Rights Movement and the Modern Nonhuman Animal Rights Movement in the United States '' . Journal of Agricultural and Environmental
Ethics. 27 ( 2 ) : 177 -- 200 . ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 013 - 9458 - 7 . ^ Jump up to : Evans , Erin ( 2010 - 07 - 01 ) . `` Constitutional
Inclusion of Animal Rights in Germany and Switzerland : How Did Animal Protection Become an Issue of National Importance ? '' . Society & Animals . 18 ( 3 ) :
231 -- 250 . ISSN 1568 - 5306 . doi : 10.1163 / 156853010X510762 . Jump up ^ `` Ethics : Animals . ''
</item 4>

<item 5>
The animal rights (or liberation, personhood, or advocacy) movement seeks to end the moral and legal divide between humans and other animals, animals’ status as
property, and their use in research, food, clothing, and entertainment. It is unusual among social movements for being created and largely sustained by
philosophers.
</item 5>

<item 6>
Animal rights movement
The use of Internet has allowed the animal rights movement to spread transnationally . For example , the Istanbul Animal Rights Movement 's theory and
repertoires of contention draw from those of various countries that have spread through the use of Internet . The Internet is also used by activists to build
community and avoid stigmatization , and may be a preferred means of activism for marginalized members , such as individuals who are fat . In 2001 , Stop
Huntingdon Animal Cruelty ( SHAC ) , an animal rights group founded in the UK with the aim of ending vivisection practices by Huntingdon Life Sciences ( HLS ) ,
published the names of targets associated with HLS on its website , situating the campaign against HLS in a globally accessible central information source that
allowed for increased support and participation by decreasing opportunity cost . SHAC.net listed targets for `` naming and shaming , '' emphasized and sent
email action alerts , and facilitated written and digital communication between activists and targets . When the UK government later prevented SHAC from
publishing reports from the ALF on its website , an activist created the Bite Back website , which was registered in the US and thus allowed the ALF to publish
reports without reprisal .
</item 6>

<item 7>
Animal rights movement
Animal rights movement - wikipedia Animal rights movement Jump to : navigation , search This article is about the social movement . For the concept , see Animal
rights . For other uses , see Animal liberation ( disambiguation ) . The animal rights movement , sometimes called the animal liberation movement , animal
personhood , or animal advocacy movement , is a social movement which seeks an end to the rigid moral and legal distinction drawn between human and non-human
animals , an end to the status of animals as property , and an end to their use in the research , food , clothing , and entertainment industries . It is one of
the few examples of a social movement that was created , and is to a large extent sustained academically , by philosophers .
</item 7>

<item 8>
Animal rights movement
Other early influences include : Upton Sinclair 's 1906 novel The Jungle , which drew attention to obscured slaughterhouse operations ; Henry Salt 's treatises
on nonhuman animal rights ; which drew from human abolitionist arguments for recognizing personhood of people considered to be property ; and the Alcott House
of New England , a community serving as a stop on the Underground Railroad and requiring its residents to eat a vegan diet . Philosopher Peter Singer The
contemporary movement is regarded as having been founded in the UK in the early 1970s by a group of Oxford university post-graduate philosophy students , now
known as the `` Oxford Group '' . The group was led by Rosalind and Stanley Godlovitch , graduate students of philosophy who had recently become vegetarians .
The Godlovitches met John Harris and David Wood , also philosophy graduates , who were soon persuaded of the arguments in favour of animal rights and themselves
became vegetarian . The group began to actively raise the issue with pre-eminent Oxford moral philosophers , including Professor Richard Hare , both personally
and in lectures . Their approach was based not on sentimentality ( `` kindness to dumb animals ' ) , but on the moral rights of animals .
</item 8>

<item 9>
The animal rights movement began in Victorian England as aristocratic campaigns against mistreatment of workhorses and stray dogs. It includes mainstream
advocates and smaller faith-based and veganarchist factions, some of whom critique capitalism; internal diversity can strengthen movements. Once considered
fringe, it gained academic, legal, and professional support from the 1980s onward and also influenced punk subcultures. U.S. protections include the 1966 Animal
Welfare Act, though enforcement is often limited and laws vary by state
</item 9>

<item 10>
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
</item 10>

<item 11>
Animal rights movement
They soon developed ( and borrowed ) a range of powerful arguments in support of their views , so that Oxford clinical psychologist Richard Ryder , who was
shortly to become part of the group , writes that `` rarely has a cause been so rationally argued and so intellectually well armed . '' It was a 1965 article by
novelist Brigid Brophy in The Sunday Times which was pivotal in helping to spark the movement . Brophy wrote : `` The relationship of Homo sapiens ( humans ) to
the other animals is one of unremitting exploitation . We employ their work ; we eat and wear them . We exploit them to serve our superstitions : whereas we
used to sacrifice them to our gods and tear out their entrails in order to foresee the future , we now sacrifice them to science , and experiment on their
entrail in the hope -- or on the mere offchance -- that we might thereby see a little more clearly into the present . '' The philosophers found this article and
were inspired by its vigorous unsentimental polemic . At about the same time , Ryder wrote three letters to the Daily Telegraph in response to Brophy 's
arguments .
</item 11>

<item 12>
Animal rights movement
An inclusive movement with strong group solidarity would decrease opportunity costs associated with participating ( e.g. , social stigmatization , lack of
alternatives , legal persecution ) and thus serve to increase and sustain participation in the movement . Current status of the movement ( edit ) The movement
is no longer viewed as hovering on the fringe . In the 1980s and 1990s , it was joined by a wide variety of academics and professionals , including lawyers ,
physicians , psychologists , veterinarians , and former vivisectionists , and is now a common subject of study in philosophy departments in Europe and North
America . Animal law courses are taught in 92 out of 180 law schools in the U.S. , and the movement has gained the support of senior legal scholars , including
Alan Dershowitz and Laurence Tribe of Harvard Law School . Chapters of animal rights law have been created in several state bar associations , and resolutions
related to animal rights are regularly proposed within the American Bar Association . In the 1980s , the movement became associated with punk subculture and
ideologies , particularly straight edge hardcore punk in the United States and anarcho - punk in the United Kingdom .
</item 12>

<item 13>
Animal rights movement
This association continues on into the 21st century , as evidenced by the prominence of vegan punk events such as Fluff Fest in Europe . Michael Socarras of
Greenberg Traurig told the Association of American Medical Colleges : `` There is a very important shift under way in the manner in which many people in law
schools and in the legal profession think about animals . This shift has not yet reached popular opinion . However , in ( the U.S. ) , social change has and can
occur through the courts , which in many instances do not operate as democratic institutions . Therefore , the evolution in elite legal opinion is extremely
significant ... '' Philosophical and legal aims ( edit ) Further information : Main animal rights philosophical approaches and Veganarchism The movement aims to
include animals in the moral community by putting the basic interests of non-human animals on an equal footing with the basic interests of human beings . A
basic interest would be , for example , not being made to suffer pain on behalf of other individual human or non-human animals . The aim is to remove animals
from the sphere of property and to award them personhood ; that is , to see them awarded legal rights to protect their basic interests .
</item 13>

<item 14>
Animal rights movement
Other books regarded as important include philosopher Tom Regan 's The Case for Animal Rights ( 1983 ) ; Created from Animals : The Moral Implications of
Darwinism by James Rachels ( 1990 ) ; Animals , Property , and the Law ( 1995 ) by legal scholar Gary Francione , Rattling the Cage : Toward Legal Rights for
Animals by another legal scholar Steven M. Wise ( 2000 ) ; and Animal Rights and Moral Philosophy by Julian H. Franklin ( 2005 ) . Gender , class , and other
factors ( edit ) The movement predominately comprises upper - class and middle - class white female members , owing this to its associations with the Victorian
English animal protection movement and American feminism and environmentalism movements . As such , the movement is widely associated in public spheres with
women , femininity , and effeminacy . Public perception of the movement is influenced by gendered evaluations ; movement outsiders tend to view activists as
irrational by virtue of overly emotional sentiments . Aware of this , activists have strategically incorporated men into positions of leadership and theory
production , in order to legitimate the movement and counter popular beliefs about the primacy of emotion in the animal rights movement .
</item 14>

<item 15>
Animal rights movement
x . ^ Jump up to : Jonsson , Patrik . `` Tracing an animal - rights philosophy '' , Christian Science Monitor , October 9 , 2001 . Jump up ^ `` Animal law
courses '' Archived March 6 , 2008 , at the Wayback Machine. , Animal Legal Defense Fund . Jump up ^ Dershowitz , Alan . Rights from Wrongs : A Secular Theory
of the Origins of Rights , 2004 , pp. 198 -- 99 , and `` Darwin , Meet Dershowitz , '' The Animals ' Advocate , Winter 2002 , volume 21 . Jump up ^ Smith ,
Wesley J. A Rat Is a Pig Is a Dog Is a Boy : The Human Cost of the Animal Rights Movement , Encounter Books , 2009 , p. 68 ^ Jump up to : `` ' Personhood '
Redefined : Animal Rights Strategy Gets at the Essence of Being Human '' Archived October 19 , 2003 , at the Wayback Machine. , Association of American Medical
Colleges . Retrieved July 12 , 2006 .
</item 15>

<item 16>
The animal-rights movement seeks to end speciesism, animals’ property status, and their use in food, research, clothing, and entertainment. Emerging in modern
form in 1970s Britain, it spans reformist nonprofits, abolitionists promoting veganism and education, and militant direct-action factions. Campaigns use
boycotts, undercover investigations, graphic imagery, online organizing, and legal advocacy. Although largely peaceful, some activists use threats or property
destruction, prompting criticism and repression. The movement has gained academic
</item 16>

<item 17>
The animal rights movement includes advocacy, activism, scholarship, law, media, and related issues such as animal testing, blood sports, livestock, meat and
poultry industries, veganism, and vegetarianism. Notable films include *The Animals Film* (1981), *A Cow at My Table* (1998), *Meet Your Meat* (2002),
*Peaceable Kingdom* (2004), *Earthlings* (2005), *Behind the Mask* (2006), *
</item 17>

<item 18>
The U.S. animal-rights movement is dominated by professional nonprofits that favor moderate welfare reforms. Abolitionists, including Gary Francione, reject
policy reform as counterproductive and advocate nonviolent education, moral persuasion, and veganism to build antispeciesist culture and economically challenge
animal agriculture. A militant faction uses tactics such as property damage, animal releases, intimidation, and violence, aiming to change society through fear;
other activists criticize these tactics as counterproductive and likely to provoke repression. Reform-oriented groups
</item 18>

<item 19>
The animal rights movement seeks to place animals’ basic interests—such as freedom from suffering—on equal moral footing with humans, ending their status as
property and securing legal personhood. Legal opinion is shifting, though popular attitudes lag. The U.S. Animal Welfare Act excludes many exhibitions and farm
animals, among others. The Great Ape Project seeks UN protection for great apes’ rights to life, liberty, and freedom from torture. Legal gains include Swiss
constitutional recognition of animals as beings (1992
</item 19>

<item 20>
Animal rights movement
, the Animal Enterprise Terrorism Act ) and does not economically or politically challenge extant systems . Smaller factions include groups focused around faith
- based animal rights theory and veganarchists , whose approach is characterized by a critique of capitalism on the grounds that it has led to mass nonhuman ,
human , and environmental exploitation . Such factionalizing , researchers have pointed out , is common to social movements and plays a role in sustaining their
health . History ( edit ) Further information : 20th century : Increase in animal use ; animal rights movement , Gary Francione , Tom Regan , Richard D. Ryder ,
and Peter Singer The Animal Rights Movement traces back to the animal protection movement in Victorian England , which was initiated by aristocratic moral
crusaders in response to the poor treatment of urban workhorses and stray dogs .
</item 20>
=== END ITEM id=f1470977e811926c ===

=== ITEM id=0f06c0f929b7a9a3 ===
Gold sentences and facts:
Sentence 0: In every High Court , there is a Chief Justice and many other judges whose number is defined by the President of India .
  Fact 0.0: Every High Court has a Chief Justice.
  Fact 0.1: Every High Court has many other judges.
  Fact 0.2: The number of other judges in a High Court is defined by the President of India.

Retrieved items:
<item 1>
The fragment summarizes a Wikipedia list of Sri Lankan Supreme Court justices, from the court’s early years (1801) through 2017. It names judges across
successive administrations and gives partial appointment and service dates, biographies, education, prior roles, and acting or leave details. Shirani
Bandaranayake was the court’s first and only woman Chief Justice. The page notes symbols and cites a 1986 history; an unrelated passage concerns India’s
nominated Rajya Sabha members.
</item 1>

<item 2>
The excerpt lists Sri Lankan Supreme Court justices numbered 98–121, appointed mainly between 1956 and 1972 under prime ministers Bandaranaike, Dahanayake, and
Senanayake. Names include Thusew Samuel Fernando, Nadaraja Sinnetamby, Henry Thambiah, Anthony Alles, Victor Tennekoon, Christopher Weeramantry, and others. It
includes partial birth/death, service, education, and prior-career details;
</item 2>

<item 3>
List of Justices of the Supreme Court of Sri Lanka
450 -- Rajapaksa Sri Lanka Law College President of the Court of Appeal of Sri Lanka Sarath de Abrew 1953 -- 2016 7 May 2014 -- January 2016 -- -- Rajapaksa Sri
Lanka Law College Judge of the Court of Appeal Priyantha Jayawardena † 7 May 2014 -- present -- 7003145000000000000 ♠ 1,450 -- Rajapaksa Sri Lanka Law College
University of Aberdeen Upali Abeyratne † 17 December 2014 -- present -- 7003122600000000000 ♠ 1,226 -- Rajapaksa Judge of the Court of Appeal Anil Goonaratne †
30 January 2015 -- present -- 7003118200000000000 ♠ 1,
</item 3>

<item 4>
President of the United States
Administrative powers Suffice it to say that the President is made the sole repository of the executive powers of the United States , and the powers entrusted
to him as well as the duties imposed upon him are awesome indeed . William Rehnquist , Nixon v. General Services Administration , 433 U.S. 425 ( 1977 ) (
dissenting opinion ) The president is the head of the executive branch of the federal government and is constitutionally obligated to `` take care that the laws
be faithfully executed '' . The executive branch has over four million employees , including members of the military . Presidents make numerous executive branch
appointments : an incoming president may make up to 6,000 before taking office and 8,000 more while serving . Ambassadors , members of the Cabinet , and other
federal officers , are all appointed by a president with the `` advice and consent '' of a majority of the Senate . When the Senate is in recess for at least
ten days , the president may make recess appointments . Recess appointments are temporary and expire at the end of the next session of the Senate . The power of
a president to fire executive officials has long been a contentious political issue .
</item 4>

<item 5>
The vice president presides over Senate procedures and may vote to break ties; convention discourages partisan intervention except in tie votes. In early 2001,
Al Gore’s vote gave Democrats Senate control through January 20, after which Dick Cheney’s vote gave Republicans control until Jim Jeffords left the party on
June 6. By February 2018, 36 vice presidents had cast 262 tie-breakers. John Adams cast 29 and John C. Calhoun 31, the record
</item 5>

<item 6>
The excerpt lists Sri Lankan Supreme Court justices numbered 75–97, appointed between 1938 and 1955. They include De Kretser II, Arthur Wijewardena, J.H.B.
Nihill, John Curtois Howard, Edward Jayetileke, Alan Rose, A.R.H. Canakeratne, Manikku Wadumestri Hendrick de Silva, Felix Reginald Dias Bandaranaike,
Chellappah Nagaling
</item 6>

<item 7>
Indian High Courts Act 1861
Appellate Jurisdiction : The appellate jurisdiction of the High Courts extends so : ( a ) The High Court can hear appeals in civil cases if the amount involved
in the case is at least Rs. 5000 . ( b ) The High Court in criminal cases hears the appeal in which the accused has been sentenced to four years imprisonment by
the Sessions Judge . v ( c ) The death sentence awarded by Sessions Judge is subject to approval by the High Court . ( d ) The High Court hear the cases
involving interpretation of the Constitution or Law . ( e ) The High Court hears the cases on income tax , sales tax etc . Power of Judicial Review : The States
High Courts like the Supreme Court has the power of Judicial Review . A High Court has the power to strike down any law of the State or any order of the
executive if it violates any provision of the constitution or curtails or takes any of the Fundamental Rights of the people . Administrative and Supervisory
Power : The State High Court performs many administrative functions within its Territorial Jurisdiction .
</item 7>

<item 8>
Indian High Courts Act 1861
Salary : The pay of the Chief Justice of a High Court is rupees 90,000 / - per month and that of the other judges is rupees 85,000 / - per month . Powers and
Functions Original Jurisdiction : The original jurisdiction of the High Court is restricted . ( a ) Every High Court under Article 226 is empowered to issue
writs , orders , directions including writs in the nature of Habeas Corpus , Mandamus , Prohibition , Quo - warranto and Certiorari or any of them to any person
or authority with in its territory for the enforcement of the Fundamental Rights and for any other purpose . ( b ) The original jurisdiction of High Court
extends to matters of admiralty , matrimonial , contempt of court and cases ordered to be transferred to High Court by lower court . ( c ) The High Courts of
Mumbai , Kolkata and Chennai have original jurisdiction on hearing straightway cases involving the Christians and Parsies . ( d ) The High Courts of Mumbai ,
Kolkata and Chennai exercise original civil jurisdiction when the amount involved is more than two thousand rupees .
</item 8>

<item 9>
Indian High Courts Act 1861
Contents ( hide ) 1 Abolishing Existing Courts 2 Qualifications of High Court Judges 3 Judicial Tenure and Seniority 4 Jurisdiction 5 References Abolishing
existing Courts ( edit ) The Act abolished the Supreme Courts at Calcutta , Madras , and Bombay ; the Sadar Diwani Adalat and the Sadar Nizamat Adalat at
Calcutta ; Sadar Adalat and Faujdari Adalat at Madras ; Sadar Diwani Adalat and Faujdari Adalat at Bombay ( § 8 ) . Qualifications of High Court judges ( edit )
Each High Court could consist of a chief justice and up to 15 judges . Under § 3 of the Act , judges could be selected from barristers ( with 5 years of
experience ) , civil servants ( with 10 years of experience including 3 years as a zillah judge ) , judges of small cause courts or sudder ameen ( with 5 years
of experience ) , or pleaders of lander courts or High Courts ( with 05 years of experience ) .
</item 9>

<item 10>
Excerpt of the Sri Lankan Supreme Court justices list, entries 35–75, covering appointments from 1900 to 1938. It names judges including Henry Lorentz Wendt,
Alexander Wood Renton, Thomas De Sampayo, Anton Bertram, Thomas Garvin, Charles Ernest St. John Branch, Philip James Macdonell, and Francis Soertsz. Some
entries include service dates, lifespans, education, or prior posts, such as chief justice, attorney general
</item 10>

<item 11>
Indian High Courts Act 1861
The High Court of a State is the highest court of the State and all other courts of the State work under it . Normally there is one High Court in every State
but there can be only one High Court for two or more States as well , according to the constitution . There is one High Court at Chandigarh for Punjab , Haryana
and Union Territory of Chandigarh . Similarly there is one High Court at Guwahati which serves Assam , Arunachal Pradesh , Mizoram and Nagaland . Composition :
In every High Court , there is a Chief Justice and many other judges whose number is defined by the President of India . Appointment of the Judges : The Chief
Justice of a High Court is appointed by the President with the consultation of the Chief Justice of the Supreme Court and the Governor of the State . The other
judges are appointed by the will of President , Governor and the Chief Justice of High Court . Qualifications for the Judges ( a ) He should be a citizen of
India .
</item 11>

<item 12>
List of Justices of the Supreme Court of Sri Lanka
Jump up ^ Current to most recent page update . Bibliography ( edit ) Amerasinghe , A.R.B. ( 1986 ) . The Supreme Court of Sri Lanka : the first 185 years .
Ratmalana , Sri Lanka : Sarvodaya Book Pub . Services . ISBN 955599000X . ( hide ) Supreme Court of Sri Lanka The Court Decisions Procedure History Court
Building Current membership Chief Justice Kanagasabapathy Sripavan Puisne Justices Priyasath Dep Eva Wansundera Buwaneka Aluwihare Sisira De Abrew Priyantha
Jayawardena Upaly Abeyratne Anil Goonaratne K.T.
</item 12>

<item 13>
The article lists justices of Sri Lanka’s Supreme Court in the order they took the judicial oath and began their terms. It notes that many held other roles,
including teaching or government counsel. Shirani Bandaranayake was the court’s 43rd Chief Justice and its first and only woman to hold the position. The list
uses symbols to identify current justices, acting appointments, demotions, and deaths in office.
</item 13>

<item 14>
Vice President of the United States
The House of Representatives would choose among the five candidates with the largest numbers of votes , with each state 's representatives together casting a
single vote . In such a case , the person who received the highest number of votes but was not chosen president would become vice president . In the case of a
tie for second , then the Senate would choose the vice president . The emergence of political parties and nationally coordinated election campaigns during the
1790s ( which the Constitution 's framers had not contemplated ) soon frustrated this original plan . In the election of 1796 , Federalist John Adams came in
first , but because the Federalist electors had divided their second vote amongst several vice presidential candidates , Democratic - Republican Thomas
Jefferson came second . Thus , the president and vice president were from opposing parties . Conflict between the two arose early on over the increasingly
turbulent relations between the U.S. and France . Ultimately , Jefferson became more an `` opposition leader '' , and actively sought to frustrate the president
's policies .
</item 14>

<item 15>
The list names three Sri Lankan Supreme Court justices appointed during President Sirisena’s tenure: Kankanithanthri Chitrasiri (3 December 2015), Nalin Perera
(3 March 2016), and Prasanna Sujeewa Jayawardena (16 June 2016), all serving at the time of the entry. Each had been a Court of Appeal judge. Education details
are listed for Chitrasiri and Perera, including study at the University
</item 15>

<item 16>
List of Justices of the Supreme Court of Sri Lanka
182 -- Sirisena Sri Lanka Law College University of Exeter Judge of the Court of Appeal Kankanithanthri Chitrasiri † 3 December 2015 -- present --
7002875000000000000 ♠ 875 -- Sirisena University of Sri Lanka Queen Mary University of London Judge of the Court of Appeal Nalin Perera † 3 March 2016 --
present -- 7002784000000000000 ♠ 784 -- Sirisena Judge of the Court of Appeal Prasanna Sujeewa Jayawardena † 16 June 2016 -- present -- 7002679000000000000 ♠
679 -- Sirisena University of Colombo Judge of the Court of Appeal See also ( edit ) List of Chief Justices of Sri Lanka List of Justices of the Supreme Court
of Sri Lanka by court composition Notes ( edit ) Jump up ^ Provisional Chief Justice Jump up ^ On leave ( 1 January - 28 April 1871 ) Jump up ^ Acting Chief
Justice ( 1 - 10 October 1879 ,
</item 16>

<item 17>
Indian High Courts Act 1861
It exercises the power of superintendence and control over all courts and tribunals throughout the territory except the military tribunals . Judicial tenure and
seniority ( edit ) Under § 5 of the Act , judges served at the pleasure of Her Majesty . The chief justice had precedence over judges , whereas judges had
seniority based on appointment . Under § 14 , the chief justice had the power to form divisions of two or more judges to hear cases . Jurisdiction ( edit )
Under article 9 of the Act , each High Court had `` all such powers and authority for and in relation to the administration of justice '' including original and
appellate jurisdiction over civil , criminal , admiralty , vice-admiralty , testamentary , intestate , and matrimonial matters . References ( edit ) Jump up ^
`` Indian High Courts Act 1861 '' . GKToday. 2011 - 10 - 17 . Retrieved 2017 - 03 - 20 . Jump up ^ Criminal Justice India Series : Punjab , 2002 . Allied
Publishers . 2002 . p. 233 .
</item 17>

<item 18>
The text concerns a list of Sri Lankan Supreme Court justices, with references to periods of leave and acting service. Its cited source is A. Ranjit B.
Amerasinghe’s *The Supreme Court of Sri Lanka: The First 185 Years* (1986). It also names then-current court members, including Chief Justice Kanagasabapathy
Sripavan and several puisne justices. The excerpt is fragmentary and includes repeated “current to most recent page update” notes.
</item 18>

<item 19>
List of Justices of the Supreme Court of Sri Lanka
Imam Central 9 January 2009 -- 20 February 2013 -- 1,503 -- Rajapaksa Judge of the Court of Appeal R.K.S. Suresh Chandra 17 June 2010 -- -- -- Rajapaksa Sathya
Hettige 10 July 2011 -- 18 April 2014 -- 1,013 -- Rajapaksa University of Colombo President of the Court of Appeal of Sri Lanka Priyasath Dep † 10 July 2011 --
present 02 March 2017 - present -- 7003248200000000000 ♠ 2,482 -- Rajapaksa University of Colombo International Institute of Social Studies Solicitor General of
Sri Lanka Eva Wansundera † North Western 7 July 2012 -- present -- 7003211900000000000 ♠ 2,
</item 19>

<item 20>
Indian High Courts Act 1861
Qualifications for the Judges ( a ) He should be a citizen of India . ( b ) He should have been ( I ) a judge for 10 years of Subordinate court under the
Judicial Service of the State or ( ii ) an Advocate for 10 years in a High Courts in India ( Article 217 ) . Tenure : Originally the age of the retirement of
the judges of the High Courts was fixed at 60 but it was raised to 62 in 1963 according to the 15th amendment of the Constitution . Removal of the Judges : A
judge may leave his office by resigning . He will send his letter of resignation to the President . His office would be considered to have been vacated if he is
appointed as a judge of the Supreme Court or is transferred to some other High Court . A judge of a High Court may also be removed like a judge of the Supreme
Court . A judge of High Court may be removed by the President if the Parliament passes a motion against him by an absolute majority and 2 / 3rd majority of the
members present and voting , both the Houses sitting separately .
</item 20>
=== END ITEM id=0f06c0f929b7a9a3 ===
