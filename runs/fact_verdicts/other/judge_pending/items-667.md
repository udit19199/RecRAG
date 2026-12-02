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

=== ITEM id=5398dd4ee1ce554a ===
Gold sentences and facts:
Sentence 0: A third series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be set in 1937 .
  Fact 0.0: A third series was confirmed to be in production by writer Simon Nye.
  Fact 0.1: Simon Nye confirmed the third series at the BFI and Radio Times Television Festival on 8 April 2017.
  Fact 0.2: Simon Nye described the third series as having some exotic new animals.
  Fact 0.3: Simon Nye said production of the third series would begin in three weeks' time.
  Fact 0.4: Production of the third series would begin upon Keeley Hawes's arrival in Corfu for filming.
  Fact 0.5: The third series will be set in 1937.

Retrieved items:
<item 1>
The Durrells
com The Durrells at epguides.com Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Durrells&oldid=821474747 '' Categories : 2016 British
television programme debuts 2010s British drama television series English - language television programs ITV television dramas Television series set in the
1930s Television shows set in Greece Hidden categories : Use dmy dates from April 2016 Use British English from April 2016 Talk Contents About Wikipedia Español
Français Italiano Edit links This page was last edited on 20 January 2018 , at 18 : 24 . About Wikipedia
</item 1>

<item 2>
The Durrells
12 6 `` Episode 6 '' Edward Hall Simon Nye 28 May 2017 ( 2017 - 05 - 28 ) 5.57 Three different children are born as a fraught Leslie is on hand to help
Lugaretzia 's daughter give birth , Louisa aids with Florence 's , and Gerry is overwhelmed with exuberance at the prospect of some otter cubs - all of which ,
as well as Corfu 's rich culture and wildlife , helps Louisa realise she should refuse to fulfill Hugh 's wish for the two of them to return to England . Hugh ,
however , finds himself in a more dangerous situation , as Vasilia , in a last - ditch attempt to win him back , and in a frantic displeasing at his choosing of
Louisa , stabs him , and flees ; Larry turns up at her doorstep for one last liaison , and she rejects him , adding more disappointment to his day as he later
discovers he has missed everything exciting , an opinion soon put to rest when Donald , prior to leaving Corfu , engages in a fight with Margo 's conceited new
lover , Zoltan .
</item 2>

<item 3>
The Durrells
The series is written by Simon Nye , directed by Steve Barron and Roger Goldby , and produced by Christopher Hall . The executive producers are Lee Morris and
Sally Woodward Gentle. Lee Durrell , Gerald Durrell 's widow and director of the Durrell Wildlife Conservation Trust , acted as consultant . The series is
partly filmed on Corfu and at Ealing Studios in London . Contents ( hide ) 1 Story 2 Characters 3 Series overview 4 Episodes 4.1 Series 1 ( 2016 ) 4.2 Series 2
( 2017 ) 4.3 Series 3 ( 2018 ) 5 Reception 6 Broadcast 7 See also 8 References 9 External links Story ( edit ) The series begins in 1935 , when Louisa Durrell
suddenly announces that she and her four children will move from Bournemouth to the Greek island of Corfu . Her husband has died some years earlier and the
family is experiencing financial problems . A Homeric battle ensues as the family adapts to life on the island which , despite a lack of electricity , is cheap
and an earthly paradise .
</item 3>

<item 4>
The Durrells
`` Episode 2 '' Steve Barron Simon Nye 10 April 2016 ( 2016 - 04 - 10 ) 7.69 As Louisa deals with a despondent Margo , suffering from unrequited love and the
middling advice from her siblings , Gerry 's continuing disregard for education and his animal collection gaining more than first hoped and Spiros ' attempts to
take her mind off her money troubles ( involving disappointing results from foraging , both for food and saleable items ) and disintegrating house , Larry ends
up requiring some rudimentary medical care from an unexpected source . `` Episode 3 '' Steve Barron Simon Nye 17 April 2016 ( 2016 - 04 - 17 ) 7.58 Louisa ,
alongside trying to avoid Sven following an argument , begins to worry over Gerry 's burgeoning relationship with a convict and , attempting to investigate the
cause of his imprisonment , finds the two stealing from the Countess 's goldfish pond . After finding she is not cut out for working at the surgery , Margo
strikes up a friendship with the Countess .
</item 4>

<item 5>
The Durrells
The show and its episodes attained high ratings on IMDb , around 8 / 10 . BROADCAST ( edit ) Internationally , the series was acquired in Australia by the Seven
Network and premiered on 24 August 2016 . In the United States , PBS began airing the show , retitled as The Durrells in Corfu , on 16 October 2016 at 8pm . The
Durrells started screening in New Zealand on 26 October 2016 on Prime TV . In Canada , the Canadian Broadcasting Corporation began airing Series 1 on 13
September 2017 . In Spain , the series has been acquired by the streaming platform Filmin . A third series of The Durrells was announced by writer Simon Nye at
the BFI and Radio Times Television Festival on 8 April 2017 . It began filming in May 2017 and is expected to air on ITV in the Spring of 2018 .
</item 5>

<item 6>
The Durrells
Internet Movie Database . Retrieved 12 August 2016 . Jump up ^ Knox , David ( 30 June 2016 ) . `` Seven picks up UK drama The Durrells '' . TV Tonight .
Retrieved 27 August 2016 . Jump up ^ Dunk , Tiffany ( 24 August 2016 ) . `` Seven takes punt that The Durrells can recreate Downton Abbey 's huge success '' .
news.com.au . Retrieved 27 August 2016 . Jump up ^ `` Screener - TV Listings - `` The Durrells in Corfu on Masterpiece '' `` . 8 October 2016 . Retrieved 8
October 2016 . Jump up ^ `` CBC ANNOUNCES FALL 2017 BROADCAST PREMIERE DATES FOR NEW AND RETURNING TELEVISION SERIES '' . CBC Media Centre . Jump up ^ `` Los
Durrell '' . Retrieved 27 September 2017 . Jump up ^ 28 day data : 7,247,000 on ITV , 1,218,000 on ITV HD and 343,
</item 6>

<item 7>
The Durrells
However , the appeal becomes ever distant to see upon their arrival . An austere life involves her attempting to withstand her three sons ' and daughter 's lack
of regard for anything other than their own interests , with Gerry befriending an animal lover and forming an exponentially growing menagerie ; Leslie 's
penchant for using firearms , until an incident compels him to give it up and search for love ; Margo discovering the local community 's less - than -
favourable attitudes toward women ; and Larry 's attempts to quell his mother proving this beyond a doubt ; all begins with a welcoming local man , Spiros ,
whose unintentional gift of a housemaid is somewhat fleetingly relieving for Louisa , until her children inevitably get in the way .
</item 7>

<item 8>
The Durrells
11 5 `` Episode 5 '' Edward Hall Simon Nye 21 May 2017 ( 2017 - 05 - 21 ) 5.49 A hastily , and ill - advisedly , thrown together cricket match does nothing to
soothe relations between the factions of the Greek and the English ex-pats - Spiros and Hugh , to be more specific - and actually works to exacerbate them .
Larry is determined to use his Britishness to repel Vasilia ( whose determination for the two of them to get married is forced upon him ) , who at first finds
his attempts charming , but her capricious nature gets the better of her and purposely kisses Hugh in full view of Louisa , prompting her to develop doubts over
the future of their relationship , and him to , in a desperate effort to keep her , speak of his intentions they should move back home to England . Meanwhile ,
Gerry finds teasing Donald with in - efficacious methods of winning over Margo a welcome distraction from his persistent attitude they must work .
</item 8>

<item 9>
The Durrells
Purveying homemade British food does n't work at first , before Spiros ' advice on how to approach the Greek boosts sales . However , news her produce has
resulted in food poisoning in the local residents is not well - received , but after discovering Vasilia has contaminated their food due to perceiving Louisa as
a rival in her attempts to repair a past relationship with Hugh , warns her off - and the whole situation absolves Larry of his chronic writer 's block , using
the situation as inspiration for his next novel . Meanwhile , Gerry becomes preoccupied with finding otters , and when his mission to get up close to one is
foiled by its death in a trap , he resolves to set up an otter breeding programme , while he develops hatred towards work - inept Leslie after he inadvertently
shoots dog Roger ; acne prompts appearance concerns for Margo , who has gained a boyfriend in monk Pavlos , but is disheartened in learning of his vow of
celibacy , and dabbles in exploring how to become a nun in response .
</item 9>

<item 10>
The Durrells
Characters ( edit ) Main Keeley Hawes as Louisa Durrell Milo Parker as Gerry Durrell Josh O'Connor as Larry Durrell Daisy Waterstone as Margo Durrell Callum
Woodhouse as Leslie Durrell Lucy Black as Florence Petrides Yorgos Karamihos as Dr. Theo Stephanides Alexis Georgoulis as Spiros Halikiopoulos Leslie Caron as
Countess Mavrodaki Ulric von der Esch as Sven Lundblad Anna Savva as Lugaretzia Errika Bigiou as Vasilia ( series 2 ) Recurring James Cosmo as Captain Creech
Maximilian Befort as Max Manolis Emmanouel as Sotos Andrew Bicknell as Headmaster Graham Seed as Mr Trevitt Liz Watts as Nancy Ben Hall as Donald Hara - Joy
Ermidi as Alexia Yorgos Tryfonas as Market Trader Nick Orestis Chaniotakis as Monk Arsenis Grimmas as Guest House Manager Spiros Kasfikis as Durrell 's House
Owner Daniel Lapaine as Hugh Jarvis Series overview ( edit ) Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 -
</item 10>

<item 11>
The Durrells
Larry finds himself stuck when Nancy insists they must move to England together , while he is hesitant to leave his family behind . Leslie suffers an injury
perusing Gerry 's makeshift zoo , leading Gerry to question his future caging animals . Margo attempts to relieve the Countess of her agoraphobia by inviting
her to the wedding party . Series 2 ( 2017 ) ( edit ) ( 1936 ) No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions )
7 `` Episode 1 '' Steve Barron Simon Nye 23 April 2017 ( 2017 - 04 - 23 ) 7.32 One year has passed , and Louisa is fed up with being poor ; to satisfy their new
contemptuous landlady Vasilia , who repossesses the family 's chairs over non-payment of rent , she sets up a market stall , the failure of which at first is
taken by delight by fellow Briton Hugh Jarvis , who proceeds to try and woo her after the family uses his olive - pressing services .
</item 11>

<item 12>
The Durrells
10 `` Episode 4 '' Edward Hall Simon Nye 14 May 2017 ( 2017 - 05 - 14 ) 5.96 The Durrells find themselves shut in when a torrential rainstorm hits Corfu , and
not only are the family dealing with the grumpiness emerging from Larry 's affliction with the mumps , but the unusual Mrs. Haddock ( arriving with Aunt
Hermione ) , who claims she is able to be in contact with the dead , and offers to conduct a seance for Louisa to engage with her deceased husband . Donald 's
insistence in conducting his tutoring duties proves annoying to Gerry , while Leslie 's aggravation grows as his indoors reclusion continues , and Margo 's also
, as her acne troubles remain unsolved .
</item 12>

<item 13>
The Durrells
See also ( edit ) Gerald Durrell 's Corfu trilogy books : My Family and Other Animals ( 1956 ) Birds , Beasts , and Relatives ( 1969 ) The Garden of the Gods (
1978 ) My Family and Other Animals , a 1987 BBC series based on the Corfu trilogy by Durrell My Family and Other Animals , a 2005 BBC telemovie based on the
1956 book by Durrell References ( edit ) Jump up ^ `` Early life of Gerald Durrell comes to TV screens soon '' . Jersey Evening Post . 24 March 2016 . Retrieved
1 April 2016 . Jump up ^ `` ITV commissions new six - part drama The Durrells '' . ITV Press Centre . 18 June 2015 . Retrieved 1 April 2016 . Jump up ^ `` The
Durrells ( TV Series 2016 -- ) '' . Internet Movie Database . Retrieved 1 April 2016 . Jump up ^ Huntman , Ruth ( 26 March 2016 ) .
</item 13>

<item 14>
The Durrells
Jump up ^ Huntman , Ruth ( 26 March 2016 ) . `` Gerald Durrell was my hero ... I married him for his zoo '' . The Guardian . Retrieved April 26 , 2017 . Jump up
^ `` SUNNIER CLIMES . Where is The Durrells filmed ? Corfu locations and Mediterranean settings for the ITV drama '' . The Sun . 28 May 2017 . Retrieved 27
December 2017 . Jump up ^ Travis , Ben ( 23 April 2017 ) . `` The Durrells , Series 2 : cast , locations , and three other things to know as the Keeley Hawes
drama returns '' . London Evening Standard . Retrieved 27 December 2017 . ^ Jump up to : `` BARB - Weekly Top 10 Programmes '' . Broadcasters ' Audience
Research Board . Retrieved 9 May 2016 . Jump up ^ `` BARB - Weekly Top 30 Programmes '' . Broadcasters ' Audience Research Board . Retrieved 9 May 2016 .
</item 14>

<item 15>
The Durrells
Jump up ^ `` Twitter - ITV Media '' . Twitter . Retrieved 11 April 2016 . Jump up ^ `` Digital Spy - Forums - The Ratings Thread ( Part 67 ) '' . Digital Spy
Forums . Retrieved 11 April 2016 . Jump up ^ `` BARB - Weekly Top 10 Programmes ( w / e 3rd April 2016 ) '' . Broadcasters ' Audience Research Board . Retrieved
11 April 2016 . Jump up ^ `` ITV Media - Press Releases - `` ITV recommissions hit drama The Durrells '' `` . ITV Media . Retrieved 16 April 2016 . Jump up ^ ``
ITV Press Centre - `` More Sun , Sea and Animals as the cast of The Durrells return to Corfu to film the second series of the ITV drama '' `` . ITV Press Centre
. ITV . Retrieved 12 August 2016 . Jump up ^ `` IMDb - The Durrells '' . Internet Movie Database . Retrieved 12 August 2016 .
</item 15>

<item 16>
The Durrells
Jump up ^ The episode 's world premiere date was at the BFI and Radio Times Television Festival on 8 April 2017 . Series 3 ( 2018 ) ( edit ) ( 1937 ) A third
series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as
having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be
set in 1937 . Reception ( edit ) Reception to the first episode was positive , with Gerard O'Donovan ( The Telegraph ) calling it `` a series that 's not only
sun - drenched and liberating , but also catches its source material 's high good humour without labouring it and weaves an authentic sense of the innocent
exoticism of the original , '' before awarding it four stars .
</item 16>

<item 17>
The Durrells
Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 - 04 - 03 ) 8 May 2016 ( 2016 - 05 - 08 ) 6 23 April 2017 ( 2017 - 04 - 23 ) 28 May 2017 (
2017 - 05 - 28 ) Episodes ( edit ) Series 1 ( 2016 ) ( edit ) ( 1935 ) No . overall No. in series Title Directed by Written by Original air date UK viewers (
millions ) `` Episode 1 '' Steve Barron Simon Nye 3 April 2016 ( 2016 - 04 - 03 ) 8.81 The island of Corfu 's distinct contrast with England is what enthrals
Bournemouth mother Louisa Durrell to uproot her disenchanted family from a life of no prospects and venture into one with a lessened need for conformity .
However , the appeal becomes ever distant to see upon their arrival .
</item 17>

<item 18>
The Durrells
5 5 `` Episode 5 '' Roger Goldby Simon Nye 1 May 2016 ( 2016 - 05 - 01 ) 6.93 A visit from some priggish relatives seems to deem the family 's immigration to
Corfu more temporary than first thought , and Louisa 's aunt 's insistence that they must return to England is made even more demanding by the revelation of her
relationship with Sven . Larry , despondent at the rejection of his novel by publishers , subdues himself into a life of labour -- soon discovering his
ineptness . Margo tries to balance her devotion to the Countess and her growing adoration for her gardener , and Gerry 's plans to embark into the world of
conservation are thrown into disarray by his attempts to feed his adopted baby owls . 6 6 `` Episode 6 '' Roger Goldby Simon Nye 8 May 2016 ( 2016 - 05 - 08 )
6.58 The family 's concerns over Sven 's true intentions are brought to light when Louisa realises that Sven 's romantic feelings for her are merely a ruse to
hide his homosexuality .
</item 18>

<item 19>
The Durrells
8 `` Episode 2 '' Steve Barron Simon Nye 30 April 2017 ( 2017 - 04 - 30 ) 6.61 After Gerry goes missing , Louisa feels she has become too complacent in her
parenting and has let her family down , particularly Larry , who is feeling downcast at the lack of response following the publication of his novel . While she
attempts to drum up support for Larry 's novel by disemminating leaflets for a reading , she resolves to give Gerry a proper education by hiring Spiros as a
tutor , who transpires to be more stringent in teaching as she thought . However , the book reading draws a marginal crowd , and Larry chides his mother for the
failure , and her generally lacklustre parenting , both before and after he receives mail praising his novel ; as a result of this and Gerry 's magpies stealing
pages of his next novel 's manuscript , Larry makes the decision to leave home .
</item 19>

<item 20>
The Durrells
The Durrells - wikipedia The Durrells Jump to : navigation , search The Durrells Genre Comedy - drama Based on The Corfu Trilogy by Gerald Durrell Written by
Simon Nye Theme music composer Ruth Barrett Country of origin United Kingdom Original language ( s ) English No. of series No. of episodes 12 Production
Executive producer ( s ) Lee Morris Sally Woodward Gentle Simon Nye Producer ( s ) Christopher Hall Cinematography Julian Court , James Aspinall Running time 46
-- 47 minutes Production company ( s ) Sid Gentle Films Masterpiece co-production Release Original network ITV Picture format 16 : 9 1080i Audio format Stereo
Original release 3 April 2016 ( 2016 - 04 - 03 ) -- present External links Website The Durrells ( also known as The Durrells in Corfu on American television )
is a British comedy - drama series based on Gerald Durrell 's three autobiographical books about his family 's four years ( 1935 -- 1939 ) on the Greek Island
of Corfu , which began airing on 3 April 2016 .
</item 20>
=== END ITEM id=5398dd4ee1ce554a ===

=== ITEM id=20d68afc78e6fe46 ===
Gold sentences and facts:
Sentence 0: The Ring of Fire is a direct result of plate tectonics : the movement and collisions of lithospheric plates . The eastern section of the ring is the result of the Nazca Plate and the Cocos Plate being subducted beneath the westward - moving South American Plate . The Cocos Plate is being subducted beneath the Caribbean Plate , in Central America . A portion of the Pacific Plate and the small Juan de Fuca Plate are being subducted beneath the North American Plate . Along the northern portion , the northwestward - moving Pacific plate is being subducted beneath the Aleutian Islands arc . Farther west , the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan . The southern portion is more complex , with a number of smaller tectonic plates in collision with the Pacific plate from the Mariana Islands , the Philippines , Bougainville , Tonga , and New Zealand ; this portion excludes Australia , since it lies in the center of its tectonic plate . Indonesia lies between the Ring of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt along the south and west from Sumatra , Java , Bali , Flores , and Timor . The famous and very active San Andreas Fault zone of California is a transform fault which offsets a portion of the East Pacific Rise under southwestern United States and Mexico . The motion of the fault generates numerous small earthquakes , at multiple times a day , most of which are too small to be felt . The active Queen Charlotte Fault on the west coast of the Haida Gwaii , British Columbia , has generated three large earthquakes during the 20th century : a magnitude 7 event in 1929 ; a magnitude 8.1 in 1949 ( Canada 's largest recorded earthquake ) ; and a magnitude 7.4 in 1970 .
  Fact 0.0: The Ring of Fire is a direct result of plate tectonics.
  Fact 0.1: Plate tectonics involves the movement and collisions of lithospheric plates.
  Fact 0.2: The eastern section of the Ring of Fire is the result of the Nazca Plate being subducted beneath the westward-moving South American Plate.
  Fact 0.3: The eastern section of the Ring of Fire is the result of the Cocos Plate being subducted beneath the westward-moving South American Plate.
  Fact 0.4: The Cocos Plate is being subducted beneath the Caribbean Plate in Central America.
  Fact 0.5: A portion of the Pacific Plate is being subducted beneath the North American Plate.
  Fact 0.6: The small Juan de Fuca Plate is being subducted beneath the North American Plate.
  Fact 0.7: Along the northern portion, the northwestward-moving Pacific plate is being subducted beneath the Aleutian Islands arc.
  Fact 0.8: Farther west, the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan.
  Fact 0.9: The southern portion of the Ring of Fire is more complex.
  Fact 0.10: In the southern portion, a number of smaller tectonic plates are in collision with the Pacific plate from the Mariana Islands, the Philippines, Bougainville, Tonga, and New Zealand.
  Fact 0.11: The southern portion of the Ring of Fire excludes Australia.
  Fact 0.12: Australia is excluded from the southern portion since it lies in the center of its tectonic plate.
  Fact 0.13: Indonesia lies between the Ring of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt.
  Fact 0.14: The Alpide belt runs along the south and west of Indonesia from Sumatra, Java, Bali, Flores, and Timor.
  Fact 0.15: The San Andreas Fault zone of California is famous and very active.
  Fact 0.16: The San Andreas Fault zone of California is a transform fault.
  Fact 0.17: The San Andreas Fault offsets a portion of the East Pacific Rise under southwestern United States and Mexico.
  Fact 0.18: The motion of the San Andreas Fault generates numerous small earthquakes, at multiple times a day.
  Fact 0.19: Most of the small earthquakes generated by the San Andreas Fault are too small to be felt.
  Fact 0.20: The Queen Charlotte Fault is active.
  Fact 0.21: The Queen Charlotte Fault is on the west coast of the Haida Gwaii, British Columbia.
  Fact 0.22: The Queen Charlotte Fault has generated three large earthquakes during the 20th century.
  Fact 0.23: One of the large Queen Charlotte Fault earthquakes was a magnitude 7 event in 1929.
  Fact 0.24: One of the large Queen Charlotte Fault earthquakes was a magnitude 8.1 event in 1949, which is Canada's largest recorded earthquake.
  Fact 0.25: One of the large Queen Charlotte Fault earthquakes was a magnitude 7.4 event in 1970.

Retrieved items:
<item 1>
Ring of Fire
Sea Scotia Sea Somov Sea Weddell Sea Landlocked seas Aral Sea Caspian Sea Dead Sea Salton Sea Book Related subjects and articles Countries of the Pacific Ring
of Fire Belize Bolivia Brazil Canada Colombia Chile Costa Rica Ecuador East Timor El Salvador Micronesia Fiji Guatemala Honduras Indonesia Japan Kiribati Mexico
New Zealand Nicaragua Palau Papua New Guinea Panama Peru Philippines Russia Samoa Solomon Islands Tonga Tuvalu United States Oceanic Trenches of the Pacific
Ring of Fire Aleutian Trench Bougainville Trench Kermadec Trench Izu Bonin Trench Japan Trench Kurile Trench Mariana Trench Middle America Trench Peru -- Chile
Trench Philippine Trench Ryukyu Trench Tonga Trench Yap Trench Tectonic Plates of the Pacific Ring of Fire Antarctic Plate Australian Plate Caribbean Plate
Cocos Plate Eurasian Plate Explorer Plate Gorda Plate Juan de Fuca Plate Nazca Plate North American Plate Pacific Plate Philippine Sea Plate Rivera Plate South
American Plate Volcanoes of the Pacific Ring of Fire Baker Bulusan Cold Bay Concepción Fuego Fuji Galeras Hood Mount Erebus Krakatoa Mayon Cascade Volcanoes
Merapi Momotombo Novarupta Parícutin Pico de
</item 1>

<item 2>
Ring of Fire
Land areas ( edit ) Papua New Guinea and tectonic plates : Pacific Plate , Australian Plate , Caroline Plate , Banda Sea Plate ( as `` Mer de Banda '' ) ,
Woodlark Plate , Bird 's Head Plate , Maoke Plate , Solomon Sea Plate , North Bismarck Plate , South Bismarck Plate and Manus Plate ( in French ) Puysegur
Trench and Macquarie Ridge Taupo Volcanic Zone Kermadec Islands Tonga Islands Fiji Islands Bougainville and Solomon Islands New Hebrides Arc Bismarck Volcanic
Arc , junction Tanimbar and Kai Islands Lesser Sunda Islands Sunda Arc Andaman and Nicobar Islands Izu - Bonin - Mariana Arc Mariana Islands Bonin Islands Izu
Islands Philippine Mobile Belt Taiwan Ryukyu Islands Japan , Boso Triple Junction Kuril Islands Kamchatka Peninsula American Cordillera North American
Cordillera Aleutian Arc Aleutian Islands Aleutian Range Eastern Alaska , U.S. Northern Cordilleran Volcanic Province Cascade Volcanic Arc and Rio Grande rift
Sierra Nevada ( U.S. )
</item 2>

<item 3>
Ring of Fire
Trans - Mexican Volcanic Belt Central America Volcanic Arc Andes North Volcanic Zone Central Volcanic Zone South Volcanic Zone Austral Volcanic Zone Scotia Arc
South Sandwich Islands Antarctica Antarctic Peninsula Victoria Land See also ( edit ) Earthquakes portal Volcanoes portal 2004 Indian Ocean earthquake and
tsunami 2010 Chile earthquake 2011 Tōhoku earthquake and tsunami Andesite line Geology of the Pacific Northwest Katsuhiko Ishibashi Pacific Rim References (
edit ) Jump up ^ `` Ring of Fire -- Pacific Ring of Fire '' . Geography.about.com. 2010 - 06 - 14 . Retrieved 2010 - 11 - 01 . Jump up ^ `` Ring of Fire '' .
USGS. 2012 - 07 - 24 . Retrieved 2013 - 06 - 13 . Jump up ^ `` Where do earthquakes occur ? '' . USGS. 2013 - 05 - 13 . Archived from the original on 2014 - 08
- 05 . Retrieved 2013 - 06 - 13 .
</item 3>

<item 4>
Ring of Fire
The next most seismically active region ( 5 -- 6 % of earthquakes and 17 % of the world 's largest earthquakes ) is the Alpide belt , which extends from Java to
the northern Atlantic Ocean via the Himalayas and southern Europe . All but three of the world 's 25 largest volcanic eruptions of the last 11,700 years
occurred at volcanoes in the Ring of Fire . The Ring of Fire is a direct result of plate tectonics : the movement and collisions of lithospheric plates . The
eastern section of the ring is the result of the Nazca Plate and the Cocos Plate being subducted beneath the westward - moving South American Plate . The Cocos
Plate is being subducted beneath the Caribbean Plate , in Central America . A portion of the Pacific Plate and the small Juan de Fuca Plate are being subducted
beneath the North American Plate . Along the northern portion , the northwestward - moving Pacific plate is being subducted beneath the Aleutian Islands arc .
Farther west , the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan .
</item 4>

<item 5>
Ring of Fire
Ring of Fire - wikipedia Ring of Fire Jump to : navigation , search For other uses , see Ring of Fire ( disambiguation ) . The Pacific Ring of Fire Tectonic
plates of the world Great ( magnitude 8.0 + ) earthquakes 1900 -- 2017 , with the majority positioned along the Ring of Fire The Ring of Fire is a major area in
the basin of the Pacific Ocean where a large number of earthquakes and volcanic eruptions occur . In a 40,000 km ( 25,000 mi ) horseshoe shape , it is
associated with a nearly continuous series of oceanic trenches , volcanic arcs , and volcanic belts and plate movements . It has 452 volcanoes ( more than 75 %
of the world 's active and dormant volcanoes ) . The Ring of Fire is sometimes called the circum - Pacific belt . About 90 % of the world 's earthquakes and 81
% of the world 's largest earthquakes occur along the Ring of Fire .
</item 5>

<item 6>
Ring of Fire
The southern portion is more complex , with a number of smaller tectonic plates in collision with the Pacific plate from the Mariana Islands , the Philippines ,
Bougainville , Tonga , and New Zealand ; this portion excludes Australia , since it lies in the center of its tectonic plate . Indonesia lies between the Ring
of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt along the south and west from Sumatra , Java , Bali , Flores ,
and Timor . The famous and very active San Andreas Fault zone of California is a transform fault which offsets a portion of the East Pacific Rise under
southwestern United States and Mexico . The motion of the fault generates numerous small earthquakes , at multiple times a day , most of which are too small to
be felt . The active Queen Charlotte Fault on the west coast of the Haida Gwaii , British Columbia , has generated three large earthquakes during the 20th
century : a magnitude 7 event in 1929 ; a magnitude 8.1 in 1949 ( Canada 's largest recorded earthquake ) ; and a magnitude 7.4 in 1970 .
</item 6>

<item 7>
Ring of Fire
Map of the Ring of Fire Ring of Fire , tectonic activity The Ring of Fire at work Physical World Map 2004 - 04 - 01 CIA World Factbook ; Robinson Projection ;
standard parallels 38 ° N and 38 ° S Regions of the world Regions of Africa Central Africa Guinea region Gulf of Guinea Cape Lopez Mayombe Igboland Mbaise
Maputaland Pool Malebo Congo Basin Chad Basin Congolese rainforests Ouaddaï highlands Ennedi Plateau East Africa African Great Lakes Albertine Rift East African
Rift Great Rift Valley Gregory Rift Rift Valley lakes Swahili coast Virunga Mountains Zanj Horn of Africa Afar Triangle Al - Habash Barbara Danakil Alps Danakil
Desert Ethiopian Highlands Gulf of Aden Gulf of Tadjoura Indian Ocean islands Comoros Islands North Africa Maghreb Barbary Coast Bashmur Ancient Libya Atlas
Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba Mountains Nubia The Sudans Upper Egypt
Western Sahara West Africa Pepper Coast Gold Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin Guinean Forests of
West
</item 7>

<item 8>
Ring of Fire
Islands Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands
Marquesas Islands Society Islands Tuamotu Kermadec Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin
Atlantic Forest Caatinga Cerrado North Caribbean South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula
Paraguaná Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes
Wet Andes Dry Andes Pariacaca mountain range Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic
Peninsula East Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic
Archipelago Finnmark Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and
seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East
</item 8>

<item 9>
Ring of Fire
Retrieved 2006 - 10 - 23 . Jump up ^ New Zealand Department of Conservation . `` Central North Island Volcanoes '' . Retrieved 2006 - 10 - 23 . Jump up ^ ``
Contingency Plan for the Auckland Volcanic Field '' ( PDF ) . Auckland Regional Council . Archived from the original ( PDF ) on 2006 - 01 - 16 . ^ Jump up to :
Skiing the Pacific Ring of Fire and Beyong : Antarctica . Retrieved 2007 - 07 - 31 . Jump up ^ `` Mount Erebus Volcano Observatory '' . New Mexico Tech .
Retrieved 2008 - 12 - 29 . External links ( edit ) Wikimedia Commons has media related to Maps of the Pacific Ring of Fire . Historic Earthquakes & Earthquake
Statistics at the United States Geological Survey DESCRIPTION : `` Ring of Fire '' , Plate Tectonics , Sea - Floor Spreading , Subduction Zones , `` Hot Spots
'' at the USGS Cascades Volcano Observatory , Vancouver , Washington Web site . Map of the Ring of Fire Ring of Fire ,
</item 9>

<item 10>
Ring of Fire
Cascade Volcanoes Merapi Momotombo Novarupta Parícutin Pico de Orizaba Pinatubo Popocatépetl Shasta Rainier Ruapehu Nevado del Ruiz Saint Helens Tambora
Taranaki Tungurahua Usu Hoodoo Edziza Tseax The Volcano Meager Garibaldi Cayley Silverthrone Volcano Mountain Other Notable Geographic Features of the Pacific
Ring of Fire Alaska Aleutian Islands American cordillera Andes Antarctica Bali Borneo Bougainville British Columbia California Cascade Range Challenger Deep
Coast Mountains Fais Island Flores Guam Honshū Insular Mountains Java Kamchatka Kurile Islands Luzon Mariana Islands Melanesia Micronesia Mindanao New Guinea
North Island ( NZL ) Northern Mariana Islands Oregon Pacific Coast Range Pacific Ocean Polynesia Rocky Mountains San Andreas Fault Queen Charlotte Fault Sierra
Madre ( PHL ) Sierra Madre ( USA ) Sierra Madre del Sur Sierra Madre Occidental Sierra Madre Oriental South Island ( NZL ) Sulawesi Timor Washington Yap Yukon
Territory Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=20d68afc78e6fe46 ===

=== ITEM id=651194020681ef8a ===
Gold sentences and facts:
Sentence 0: Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ; sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
  Fact 0.0: Lynne is the eldest of the Slater sisters.
  Fact 0.1: Lynne arrives in Albert Square in 2000.
  Fact 0.2: Lynne arrives in Albert Square with her family.
  Fact 0.3: Lynne's father is Charlie, played by Derek Martin.
  Fact 0.4: Lynne's sister Kat is played by Jessie Wallace.
  Fact 0.5: Lynne's sister Little Mo is played by Kacey Ainsworth.
  Fact 0.6: Lynne's sister Zoe is played by Michelle Ryan.
  Fact 0.7: Lynne's grandmother is Mo, played by Laila Morse.
  Fact 0.8: Unlike Little Mo and Zoe, Lynne is aware that Zoe is in fact Kat's daughter.
  Fact 0.9: Lynne helps keep the family secret that Zoe is Kat's daughter until Kat reveals the truth to Zoe.

Retrieved items:
<item 1>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 1>

<item 2>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 2>

<item 3>
The cast list covers recurring actors and characters across *Slasher*’s seasons *The Executioner* and *Guilty Party*. Season 1 stars Katie McGrath as Sarah
Bennett, an artist who returns to Waterbury with her husband and opens an art gallery. Other listed cast members include Brandon Jay McLaren, Steve Byers,
Patrick Garrow, Dean McDermott, Paula Brancati, and Christopher Jacot.
</item 3>

<item 4>
Lynne Hobbs (née Slater), played by Elaine Lordan, was an EastEnders regular from September 2000 to July 2004. A feisty, loud-mouthed café worker, she was part
of the Slater family introduced by producer John Yorke in 2000. Her relatives included father Charlie and sisters Kat, Little Mo and Belinda; she married Garry
Hobbs in 2001 and had daughter Vivienne. Lordan and producers mutually agreed Lyn
</item 4>

<item 5>
Lynne Hobbs
Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie McFarlane Poppy Meadow Darren Miller Demi Miller Keith Miller Mickey Miller Rosie Miller Rob Minter
Archie Mitchell Ben Mitchell Danny Mitchell Glenda Mitchell Grant Mitchell Jamie Mitchell Kate Mitchell Little Mo Mitchell Peggy Mitchell Ronnie Mitchell Roxy
Mitchell Sam Mitchell Tiffany Mitchell Vinnie Monks Alfie Moon Anthony Moon Danny Moon Eddie Moon Jake Moon Michael Moon Nana Moon Spencer Moon Tyler Moon
Trevor Morgan Rod Norman Andy O'Brien Mercy Olubunmi Ali Osman Mehmet Osman Sue Osman Steve Owen Annie Palmer George Palmer Lola Pearce Minty Peterson Frankie
Pierre Paul Priestly Irene Raymond Louise Raymond Simon Raymond Terry Raymond Dennis Rickman Binnie Roberts Roly Willy Roper Matthew Rose Colin Russell Mandy
Salter Trevor Short Lydia Simmonds Ethel Skinner Charlie Slater Sean Slater Zoe Slater Leon Small Babe Smith Gus Smith Mary Smith Dan Sullivan Gavin Sullivan
Dawn Swann Celestine and Etta Tavernier Clyde Tavernier Hattie Tavernier Jules Tavernier Kelly Taylor Heather Trott Anthony Trueman Paul Trueman Yolande Trueman
Owen Turner Angie Watts Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe
</item 5>

<item 6>
An extensive EastEnders character roster, including the Cotton, di Marco, Fowler, Jackson, Masood, Mitchell, Miller, Moon, Slater, Tavernier, Trueman, Watts and
Wicks families. It also lists numerous individual characters, from Lynne Hobbs, Dotty Cotton and Nick Cotton to Syed and Zainab Masood, Peggy and Grant
Mitchell, Alfie Moon, Kat and Zoe Slater, Den Watts and Wellard. Some names are repeated.
</item 6>

<item 7>
Lynne Hobbs
In January 2016 , Lynne attends Charlie 's funeral off - screen . Creation and development ( edit ) In 2000 , EastEnders ' executive producer John Yorke decided
to introduce the `` classic '' Slater family . He felt the show needed to go back to its roots and bring back some traditional values . BBC 's head of drama ,
Mal Young commented , `` We do not have enough solid families in the soap , there were a lot of fractured families and people who were alone . '' The family
were created as a replacement for the di Marco family , who were axed by Yorke . The family consisted of , grandmother Mo Harris ( Laila Morse ) , father
Charlie ( Derek Martin ) , his four children , Lynne ( Elaine Lordan ) , Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) , Zoe ( Michelle Ryan ) , as
well as Lynne 's boyfriend Garry Hobbs ( Ricky Groves ) . It later transpired that Kat was the mother of Zoe , after being raped by her uncle Harry Slater (
Michael Elphick ) .
</item 7>

<item 8>
Lynne Hobbs
links ( edit ) Lynne Hobbs at BBC Online EastEnders characters Present and future characters Kathy Beale Sharon Watts Ian Beale Dot Cotton Martin Fowler Phil
Mitchell Sonia Fowler Robbie Jackson Mel Owen Billy Mitchell Mo Harris Kat Slater Patrick Trueman Louise Mitchell Bobby Beale Stacey Slater Jean Slater Honey
Mitchell Denise Fox Max Branning Janet Mitchell Shirley Carter Jay Brown Rainie Cross Masood Ahmed Jack Branning Whitney Dean Tiffany Butcher Kim Fox Cora Cross
Tina Carter Linda Carter Mick Carter Charlie Cotton ( hide ) Past characters AJ Ahmed Della Alexander Johnny Allen Ruby Allen Aunt Sal Tom Banks Geoff Barnes
Clare Bates Debbie Bates Laurie Bates Nigel Bates Cindy Beale Jane Beale Laura Beale Lou Beale Lucy Beale Pete Beale Peter Beale Steven Beale Polly Becker Adam
Best Manda Best Abi Branning Alice Branning April Branning Bradley Branning Derek Branning Jim Branning Lauren Branning Suzy Branning Tanya Branning Aidan
Brosnan Diane Butcher Frank Butcher Janine Butcher Liam Butcher Mo Butcher Pat Butcher Ricky Butcher Kelvin Carpenter Tony Carpenter Nancy Carter Stan Carter
Zsa Zsa Carter Lorna Cartwright Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986
</item 8>

<item 9>
Slasher (TV series)
When Keira wakes up she sees Peter hanging . She also finds a letter Peter wrote to Talvinder 's parents , confessing to the crime , trying to give them closure
. Admitting that Owen was innocent , they laid the crime on him . Skip ahead a bit : Keira is safe , back home . She meets with Dawn , who 's preparing to turn
herself in to the police , to atone for her terrible sins . From a distance , Judith watches them , still followed by the haunting ghost of her son . Neither of
them have forgotten Dawn , they 'll wait until she 's free . Development and production ( edit ) Aaron Martin was inspired to write Slasher after his work on
the first season of the medical series Saving Hope , including his writing of two Hope episodes where , in his words , `` people got chopped up . '' Martin
would write the first episode of Slasher as a spec script , with two intentions for doing so : To offer it to prospective studios , and to show a writing style
that was different from his previous work ( e.g. Saving Hope , Degrassi : The Next Generation , Being Erica ) .
</item 9>

<item 10>
The material covers several soap and wrestling figures. Gina Tognoni is an American daytime actress known for *One Life to Live*, *Guiding Light* and *The Young
and the Restless*, winning two Daytime Emmys. Sheila Carter, played mainly by Kimberlin Brown, is a notorious, murderous villain who crossed between *The Young
and the Restless* and *The Bold and the Beautiful*. Lynne Hobbs was an *EastEnders* Slater sister whose marriage ended after a
</item 10>

<item 11>
Lynne Hobbs
Lynne is a fierce judge of right and wrong , although she is not always able to practise what she preaches . She has a turbulent relationship with husband Garry
( Ricky Groves ) , but despite her complaints about him , it ends up being Lynne 's adultery that puts their relationship in jeopardy long before Garry strays .
Contents ( hide ) 1 Storylines 1.1 Backstory 1.2 2000 -- 2004 2 Creation and development 3 In popular culture 4 References 5 External links Storylines ( edit )
Backstory ( edit ) Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ;
sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne
is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
</item 11>

<item 12>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 12>

<item 13>
For series 2, judge Karen Kresge did not return; five-time European champion Natalia Bestemianova replaced her. Neil Fox, Phil Gayle, Ulrika Jonsson, Stephen
Gately, Kay Burley, Lisa Scott-Lee, Lee Sharpe and Emily Symons were eliminated in that order. Duncan James finished third, Clare Buckfield second, and rugby
player Kyran Bracken won with partner Melanie Lambert. Phillip Schofield confirmed series 3 at the BAFTA
</item 13>

<item 14>
Slasher (TV series)
Cast and characters ( edit ) Recurring cast members ( edit ) Actor Character per season The Executioner Guilty Party Katie McGrath Sarah Bennett Does not appear
Brandon Jay McLaren Dylan Bennett Does not appear Steve Byers Cam Henry Does not appear Patrick Garrow Tom Winston Does not appear Dean McDermott Iain Vaughn
Alan Haight Christopher Jacot Robin Turner Antoine Wendy Crewson Brenda Merrit Does not appear Leslie Hope Does not appear Judith Berry Lovell Adams - Gray Does
not appear Peter Broome Paula Brancati Jana Singer Dawn Duguin Jim Watson Young Alan Henry Noah Jenkins Paulino Nunes Does not appear Mark Rankin Ty Olsson Does
not appear Benny Ironside Joanne Vannicola Debbie Renée Sebastian Pigott Does not appear Owen `` Wren '' Turnbull Madison Cheeatow Does not appear Keira Melinda
Shankar Does not appear Talvinder Gill Kaitlyn Leeb Does not appear Susan Lam Rebecca Liddiard Does not appear Andi Criss Jefferson Brown Trent McBride Gene
Season 1 : the Executioner ( edit ) Main ( edit ) Katie McGrath as Sarah Bennett . An artist , Sarah returns with her husband to Waterbury , where she becomes
proprietor of her own art gallery .
</item 14>

<item 15>
Lynne Hobbs
Unsourced material may be challenged and removed . ( March 2011 ) ( Learn how and when to remove this template message ) Lynne Hobbs EastEnders character
Portrayed by Elaine Lordan Duration 2000 -- 2004 First appearance Episode 2003 18 September 2000 ( 2000 - 09 - 18 ) Last appearance Episode 2756 2 July 2004 (
2004 - 07 - 02 ) Created by Tony Jordan Introduced by John Yorke Spin - off appearances Slaters in Detention ( 2003 ) Classification Former ; regular Profile
Other names Lynne Slater Occupation Café worker ( show ) Family Father Charlie Slater Mother Viv Slater Sisters Kat Slater Little Mo Mitchell Belinda Peacock
Husband Garry Hobbs ( 2001 -- 2004 ) Daughters Vivienne Hobbs Grandmothers Mo Harris Uncles Harry Slater Nephews Freddie Mitchell Nieces Zoe Slater Lynne Hobbs
( also Slater ) is a fictional character from the BBC soap opera EastEnders , played by Elaine Lordan from September 2000 to July 2004 .
</item 15>

<item 16>
Dancing on Ice
Cousins was absent for weeks 6 and 7 due to commentating the 2014 Winter Olympics , so former judge Nicky Slater returned in his place and Barber was temporary
head judge . Celebrity Original series Professional partner Status Jorgie Porter Series 7 -- 2nd Sylvain Longchambon Eliminated 1st Joe Pasquale Series 8 -- 7th
Robin Johnstone Eliminated 2nd David Seaman Series 1 -- 4th Frankie Poultney Eliminated 3rd Gary Lucy Series 5 -- 2nd Katie Stainsby Eliminated 4th Todd Carty
Series 4 -- 9th Alexandra Schauman Eliminated 5th Zaraah Abrahams Series 3 -- 3rd Andrew Buchanan Eliminated 6th Bonnie Langford Series 1 -- 3rd Andrei Lipanov
Eliminated 7th Gareth Gates Series 3 -- 4th Brianne Delcourt Eliminated 8th Suzanne Shaw Series 3 -- 1st Matt Evers Eliminated 9th Kyran Bracken Series 2 -- 1st
Nina Ulanova Eliminated 10th Sam Attwater Series 6 -- 1st
</item 16>

<item 17>
Lynne Hobbs, eldest of the Slater sisters, arrives in Albert Square in 2000 with her family and helps keep the secret that Zoe is Kat’s daughter. She wants
marriage and a family with her reluctant boyfriend, mechanic Garry, and eventually marries him. After clashing with co-worker Janine, Lynne becomes attracted to
Beppe and sleeps with him just before the wedding. In 2002, she rekindles things with ex-fiancé Jason, who
</item 17>

<item 18>
Lynne Hobbs
Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe Wicks Kevin Wicks Lorraine Wicks Simon Wicks Debbie Wilkins Cindy Williams
James Willmott - Brown Willy May Wright Lists of characters By year : 1985 1986 2017 2018 Others : Flaherty family Dickens Hill inmates The Banned band members
Characters from spin - offs Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lynne_Hobbs&oldid=838104750 '' Categories : EastEnders characters
Fictional characters introduced in 2000 Female characters in television Hidden categories : Articles needing additional references from March 2011 All articles
needing additional references All articles with unsourced statements Articles with unsourced statements from January 2011 Use dmy dates from March 2011 Talk
Contents About Wikipedia Gaeilge Edit links This page was last edited on 24 April 2018 , at 23 : 33 . About Wikipedia
</item 18>

<item 19>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 19>

<item 20>
The page identifies Lynne Hobbs as an EastEnders character, introduced in 2000, and a female television character. Most of the text is navigation linking to
present and past EastEnders characters and character lists by year. The page was last edited on 24 April 2018; it provides no further details about Hobbs.
</item 20>
=== END ITEM id=651194020681ef8a ===

=== ITEM id=9119f762f458cbb4 ===
Gold sentences and facts:
Sentence 0: Country Name of animal Scientific name Pictures Ref . Algeria Fennec fox Vulpes zerda Angola Red - crested turaco ( national bird ) Tauraco erythrolophus Anguilla Zenaida dove Zenaida aurita Antigua and Barbuda Fallow deer ( national animal ) Dama dama Frigate ( national bird ) Fregata magnificens Hawksbill turtle ( national sea creature ) Eretmochelys imbricata Argentina Rufous hornero Furnarius rufus Australia Red kangaroo ( national animal ) Macropus rufus Emu ( national bird ) Dromaius novaehollandiae Austria Black eagle Ictinaetus malaiensis Azerbaijan Karabakh horse Equus ferus caballus Bangladesh Royal Bengal tiger ( national animal ) Panthera tigris tigris Magpie robin ( national bird ) Copsychus saularis Ilish ( national fish ) Tenualosa ilisha Belarus European bison Bison bonasus Belgium Lion ( heraldic Leo Belgicus ) Panthera leo Belize Baird 's tapir ( national animal ) Tapirus bairdii Keel - billed toucan ( national bird ) Ramphastos sulfuratus Bhutan Druk Mythical Takin Budorcas taxicolor Brazil Rufous - bellied thrush Turdus rufiventris Cambodia Kouprey Bos sauveli Canada North American beaver ( sovereignty animal symbol ) Castor canadensis Canadian horse ( national horse ) Equus ferus caballus China Giant panda ( national animal ) Ailuropoda melanoleuca Chinese dragon ( national animal ) Mythical Red - crowned crane ( national bird ) Grus japonensis Democratic Republic of the Congo Okapi Okapia johnstoni Colombia Andean condor Vultur gryphus Costa Rica Yigüirro ( national bird ) Turdus grayi White - tailed deer ( national animal ) Odocoileus virginianus West Indian manatee ( national aquatic animal ) Trichechus manatus Croatia Pine marten Martes martes Cuba Cuban trogon Priotelus temnurus Cyprus Cypriot mouflon Ovis orientalis Czech Republic Double - tailed lion Mythical Denmark Mute swan ( national bird ) Cygnus olor Small tortoiseshell ( national butterfly ) Aglais urticae Egypt Steppe eagle Aquila nipalensis Estonia Barn swallow ( national bird ) Hirundo rustica Eritrea Arabian camel Camelus dromedarius Ethiopia Lion Panthera leo Faroe Islands Eurasian oystercatcher ( national bird ) Haematopus ostralgus Finland Brown bear ( national animal ) Ursus arctos Whooper swan ( national bird ) Cygnus cygnus Holly blue ( national butterfly ) Celastrina argiolus European perch ( national fish ) Perca fluviatilis Seven - spot ladybird ( national insect ) Coccinella septempunctata France Gallic rooster Gallus gallus domesticus Germany Unspecified Eagle Members of Accipitridae Greece Phoenix Mythical Dolphins Delphinus Guatemala Quetzal Pharomachrus mocinno Haiti Hispaniolan Trogan Priotelus roseigaster Honduras White - tailed deer Odocoileus virginianus Hungary Turul Mythical ( most probably Falco cherrug ) Iceland Gyrfalcon Falco rusticolus India Bengal tiger ( National predator ) Panthera tigris tigris Indian peafowl ( National bird ) Pavo cristatus King cobra ( National reptile ) Ophiophagus hannah Ganges river dolphin ( National aquatic animal ) Platanista gangetica gangetica Indian elephant ( National heritage animal ) Elephas maximus indicus Indonesia Komodo dragon ( national animal ) Varanus komodoensis Garuda ( historic national animal ) Mythical Iran Persian lion Panthera leo persica Iraq Chukar partridge Alectoris chukar Goat ( KRG ) Capra aegagrus Israel Hoopoe ( national bird ) Upupa epops Jamaica Red - billed streamertail Trochilus polytmus Japan Green pheasant ( national bird ) Phasianus versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail ( national bird ) Motacilla alba Two - spotted ladybird ( national insect ) Adalia bipunctata Lithuania White stork Ciconia ciconia Macedonia Lion ( in Macedonian heraldry ) Panthera leo Madagascar Zebu ( in Malagasy heraldry ) Bos primigenius indicus Ring - tailed lemur ( national animal ) Lemur catta Malaysia Malayan tiger ( national animal ) Panthera tigris jacksoni Malta Pharaoh Hound ( national animal ) Canis lupus familiaris ( 1 ) Moldova Aurochs ( national animal ) Bos primigenius Mauritius Dodo Raphus cucullatus Mexico Golden eagle ( national animal ) Aquila chrysaetos Xoloitzcuintli ( national dog ) Canis lupus familiaris Jaguar ( national mammal ) Panthera onca Grasshopper ( national arthropod ) Sphenarium purpurascens Vaquita ( national marine mammal ) Phocoena sinus Nepal Cow ( national animal ) Bos taurus indicus Danphe ( national bird ) Lophophorus impejanus Netherlands Lion ( heraldic symbol ) Panthera leo Black - tailed godwit ( national bird ) Limosa limosa New Zealand Kiwi Apteryx sp . North Korea Chollima Mythical Norway Lion ( royal national animal ) Panthera leo White - throated dipper ( national bird ) Cinclus cinclus Fjord horse ( national horse ) Equus ferus caballus Oman Arabian oryx ( national animal ) Oryx leucoryx Pakistan Markhor ( National animal ) Capra falconeri Indus river dolphin ( National aquatic mammal ) Platanista indicus minor minor Chukar ( National bird ) Alectoris chukar Indus crocodile ( National reptile ) Crocodylus palustris Shaheen falcon ( Heritage bird ) Falco peregrinus peregrinator Snow leopard ( National predator ) Panthera uncia Panama Harpy eagle Harpia harpyja Papua New Guinea Dugong ( national marine mammal ) Dugong dugon Peru Vicuña ( national animal ) Vicugna vicugna Philippines Carabao ( national animal ) Bubalus bubalis Philippine eagle ( national bird ) Pithecophaga jefferyi Poland White - tailed eagle ( national bird ) Haliaeetus albicilla White stork ( national bird ) Ciconia ciconia European bison ( national animal ) Bison bonasus Qatar Arabian oryx Oryx leucoryx Romania Lynx Lynx lynx Russia Eurasian brown bear Ursus arctos arctos Rwanda Leopard Panthera pardus Saint Vincent and the Grenadines Saint Vincent amazon Amazona guildingii Serbia Wolf Canis lupus lupus White eagle Mythical Lynx Lynx lynx Somalia Leopard ( national animal ) Panthera pardus South Africa Springbok ( national animal ) Antidorcas marsupialis Blue crane ( national bird ) Anthropoides paradiseus Galjoen ( national fish ) Dichistius capensis South Korea Siberian tiger Panthera tigris altaica Korean magpie ( national bird ) Pica ( pica ) sericea Sri Lanka Sri Lankan junglefowl ( national bird ) Gallus lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant Elephas maximus United Arab Emirates Arabian oryx ( national animal ) Oryx leucoryx Peregrine falcon ( national bird ) Falco peregrinus United Kingdom Lion ( United Kingdom , England , Scotland , Wales ) Panthera leo Bulldog ( Britain as `` British Bulldog '' ) Canis lupus familiaris Red kite ( Wales ) Milvus milvus Unicorn ( Scotland ) Mythical Y Ddraig Goch ( Welsh Dragon Wales ) Mythical United States Bald eagle ( national bird ) Haliaeetus leucocephalus American bison ( national mammal ) Bison bison
  Fact 0.0: In Algeria, the Fennec fox (Vulpes zerda) is listed as the animal.
  Fact 0.1: In Angola, the Red-crested turaco (Tauraco erythrolophus) is listed as the national bird.
  Fact 0.2: In Anguilla, the Zenaida dove (Zenaida aurita) is listed.
  Fact 0.3: In Antigua and Barbuda, the Fallow deer (Dama dama) is listed as the national animal.
  Fact 0.4: In Antigua and Barbuda, the Frigate (Fregata magnificens) is listed as the national bird.
  Fact 0.5: In Antigua and Barbuda, the Hawksbill turtle (Eretmochelys imbricata) is listed as the national sea creature.
  Fact 0.6: In Argentina, the Rufous hornero (Furnarius rufus) is listed.
  Fact 0.7: In Australia, the Red kangaroo (Macropus rufus) is listed as the national animal.
  Fact 0.8: In Australia, the Emu (Dromaius novaehollandiae) is listed as the national bird.
  Fact 0.9: In Austria, the Black eagle (Ictinaetus malaiensis) is listed.
  Fact 0.10: In Azerbaijan, the Karabakh horse (Equus ferus caballus) is listed.
  Fact 0.11: In Bangladesh, the Royal Bengal tiger (Panthera tigris tigris) is listed as the national animal.
  Fact 0.12: In Bangladesh, the Magpie robin (Copsychus saularis) is listed as the national bird.
  Fact 0.13: In Bangladesh, the Ilish (Tenualosa ilisha) is listed as the national fish.
  Fact 0.14: In Belarus, the European bison (Bison bonasus) is listed.
  Fact 0.15: In Belgium, the Lion (Panthera leo) is listed as the heraldic Leo Belgicus.
  Fact 0.16: In Belize, Baird's tapir (Tapirus bairdii) is listed as the national animal.
  Fact 0.17: In Belize, the Keel-billed toucan (Ramphastos sulfuratus) is listed as the national bird.
  Fact 0.18: In Bhutan, the Druk is listed as a mythical animal.
  Fact 0.19: In Bhutan, the Takin (Budorcas taxicolor) is listed.
  Fact 0.20: In Brazil, the Rufous-bellied thrush (Turdus rufiventris) is listed.
  Fact 0.21: In Cambodia, the Kouprey (Bos sauveli) is listed.
  Fact 0.22: In Canada, the North American beaver (Castor canadensis) is listed as the sovereignty animal symbol.
  Fact 0.23: In Canada, the Canadian horse (Equus ferus caballus) is listed as the national horse.
  Fact 0.24: In China, the Giant panda (Ailuropoda melanoleuca) is listed as the national animal.
  Fact 0.25: In China, the Chinese dragon is listed as a mythical national animal.
  Fact 0.26: In China, the Red-crowned crane (Grus japonensis) is listed as the national bird.
  Fact 0.27: In the Democratic Republic of the Congo, the Okapi (Okapia johnstoni) is listed.
  Fact 0.28: In Colombia, the Andean condor (Vultur gryphus) is listed.
  Fact 0.29: In Costa Rica, the Yigüirro (Turdus grayi) is listed as the national bird.
  Fact 0.30: In Costa Rica, the White-tailed deer (Odocoileus virginianus) is listed as the national animal.
  Fact 0.31: In Costa Rica, the West Indian manatee (Trichechus manatus) is listed as the national aquatic animal.
  Fact 0.32: In Croatia, the Pine marten (Martes martes) is listed.
  Fact 0.33: In Cuba, the Cuban trogon (Priotelus temnurus) is listed.
  Fact 0.34: In Cyprus, the Cypriot mouflon (Ovis orientalis) is listed.
  Fact 0.35: In the Czech Republic, the Double-tailed lion is listed as a mythical animal.
  Fact 0.36: In Denmark, the Mute swan (Cygnus olor) is listed as the national bird.
  Fact 0.37: In Denmark, the Small tortoiseshell (Aglais urticae) is listed as the national butterfly.
  Fact 0.38: In Egypt, the Steppe eagle (Aquila nipalensis) is listed.
  Fact 0.39: In Estonia, the Barn swallow (Hirundo rustica) is listed as the national bird.
  Fact 0.40: In Eritrea, the Arabian camel (Camelus dromedarius) is listed.
  Fact 0.41: In Ethiopia, the Lion (Panthera leo) is listed.
  Fact 0.42: In the Faroe Islands, the Eurasian oystercatcher (Haematopus ostralgus) is listed as the national bird.
  Fact 0.43: In Finland, the Brown bear (Ursus arctos) is listed as the national animal.
  Fact 0.44: In Finland, the Whooper swan (Cygnus cygnus) is listed as the national bird.
  Fact 0.45: In Finland, the Holly blue (Celastrina argiolus) is listed as the national butterfly.
  Fact 0.46: In Finland, the European perch (Perca fluviatilis) is listed as the national fish.
  Fact 0.47: In Finland, the Seven-spot ladybird (Coccinella septempunctata) is listed as the national insect.
  Fact 0.48: In France, the Gallic rooster (Gallus gallus domesticus) is listed.
  Fact 0.49: In Germany, the Unspecified Eagle (a member of Accipitridae) is listed.
  Fact 0.50: In Greece, the Phoenix is listed as a mythical animal.
  Fact 0.51: In Greece, the Dolphins (Delphinus) are listed.
  Fact 0.52: In Guatemala, the Quetzal (Pharomachrus mocinno) is listed.
  Fact 0.53: In Haiti, the Hispaniolan Trogan (Priotelus roseigaster) is listed.
  Fact 0.54: In Honduras, the White-tailed deer (Odocoileus virginianus) is listed.
  Fact 0.55: In Hungary, the Turul is listed as a mythical animal, most probably Falco cherrug.
  Fact 0.56: In Iceland, the Gyrfalcon (Falco rusticolus) is listed.
  Fact 0.57: In India, the Bengal tiger (Panthera tigris tigris) is listed as the National predator.
  Fact 0.58: In India, the Indian peafowl (Pavo cristatus) is listed as the National bird.
  Fact 0.59: In India, the King cobra (Ophiophagus hannah) is listed as the National reptile.
  Fact 0.60: In India, the Ganges river dolphin (Platanista gangetica gangetica) is listed as the National aquatic animal.
  Fact 0.61: In India, the Indian elephant (Elephas maximus indicus) is listed as the National heritage animal.
  Fact 0.62: In Indonesia, the Komodo dragon (Varanus komodoensis) is listed as the national animal.
  Fact 0.63: In Indonesia, the Garuda is listed as the historic national animal, a mythical one.
  Fact 0.64: In Iran, the Persian lion (Panthera leo persica) is listed.
  Fact 0.65: In Iraq, the Chukar partridge (Alectoris chukar) is listed.
  Fact 0.66: In Iraq, the Goat (Capra aegagrus) is listed for KRG.
  Fact 0.67: In Israel, the Hoopoe (Upupa epops) is listed as the national bird.
  Fact 0.68: In Jamaica, the Red-billed streamertail (Trochilus polytmus) is listed.
  Fact 0.69: In Japan, the Green pheasant (Phasianus versicolor) is listed as the national bird.
  Fact 0.70: In Japan, the Carp (Cyprinus carpio) is listed as the national fish.
  Fact 0.71: In Latvia, the White wagtail (Motacilla alba) is listed as the national bird.
  Fact 0.72: In Latvia, the Two-spotted ladybird (Adalia bipunctata) is listed as the national insect.
  Fact 0.73: In Lithuania, the White stork (Ciconia ciconia) is listed.
  Fact 0.74: In Macedonia, the Lion (Panthera leo) is listed as the animal in Macedonian heraldry.
  Fact 0.75: In Madagascar, the Zebu (Bos primigenius indicus) is listed as the animal in Malagasy heraldry.
  Fact 0.76: In Madagascar, the Ring-tailed lemur (Lemur catta) is listed as the national animal.
  Fact 0.77: In Malaysia, the Malayan tiger (Panthera tigris jacksoni) is listed as the national animal.
  Fact 0.78: In Malta, the Pharaoh Hound (Canis lupus familiaris) is listed as the national animal, with reference 1.
  Fact 0.79: In Moldova, the Aurochs (Bos primigenius) is listed as the national animal.
  Fact 0.80: In Mauritius, the Dodo (Raphus cucullatus) is listed.
  Fact 0.81: In Mexico, the Golden eagle (Aquila chrysaetos) is listed as the national animal.
  Fact 0.82: In Mexico, the Xoloitzcuintli (Canis lupus familiaris) is listed as the national dog.
  Fact 0.83: In Mexico, the Jaguar (Panthera onca) is listed as the national mammal.
  Fact 0.84: In Mexico, the Grasshopper (Sphenarium purpurascens) is listed as the national arthropod.
  Fact 0.85: In Mexico, the Vaquita (Phocoena sinus) is listed as the national marine mammal.
  Fact 0.86: In Nepal, the Cow (Bos taurus indicus) is listed as the national animal.
  Fact 0.87: In Nepal, the Danphe (Lophophorus impejanus) is listed as the national bird.
  Fact 0.88: In the Netherlands, the Lion (Panthera leo) is listed as the heraldic symbol.
  Fact 0.89: In the Netherlands, the Black-tailed godwit (Limosa limosa) is listed as the national bird.
  Fact 0.90: In New Zealand, the Kiwi (Apteryx sp.) is listed.
  Fact 0.91: In North Korea, the Chollima is listed as a mythical animal.
  Fact 0.92: In Norway, the Lion (Panthera leo) is listed as the royal national animal.
  Fact 0.93: In Norway, the White-throated dipper (Cinclus cinclus) is listed as the national bird.
  Fact 0.94: In Norway, the Fjord horse (Equus ferus caballus) is listed as the national horse.
  Fact 0.95: In Oman, the Arabian oryx (Oryx leucoryx) is listed as the national animal.
  Fact 0.96: In Pakistan, the Markhor (Capra falconeri) is listed as the National animal.
  Fact 0.97: In Pakistan, the Indus river dolphin (Platanista indicus minor minor) is listed as the National aquatic mammal.
  Fact 0.98: In Pakistan, the Chukar (Alectoris chukar) is listed as the National bird.
  Fact 0.99: In Pakistan, the Indus crocodile (Crocodylus palustris) is listed as the National reptile.
  Fact 0.100: In Pakistan, the Shaheen falcon (Falco peregrinus peregrinator) is listed as the Heritage bird.
  Fact 0.101: In Pakistan, the Snow leopard (Panthera uncia) is listed as the National predator.
  Fact 0.102: In Panama, the Harpy eagle (Harpia harpyja) is listed.
  Fact 0.103: In Papua New Guinea, the Dugong (Dugong dugon) is listed as the national marine mammal.
  Fact 0.104: In Peru, the Vicuña (Vicugna vicugna) is listed as the national animal.
  Fact 0.105: In the Philippines, the Carabao (Bubalus bubalis) is listed as the national animal.
  Fact 0.106: In the Philippines, the Philippine eagle (Pithecophaga jefferyi) is listed as the national bird.
  Fact 0.107: In Poland, the White-tailed eagle (Haliaeetus albicilla) is listed as the national bird.
  Fact 0.108: In Poland, the White stork (Ciconia ciconia) is listed as the national bird.
  Fact 0.109: In Poland, the European bison (Bison bonasus) is listed as the national animal.
  Fact 0.110: In Qatar, the Arabian oryx (Oryx leucoryx) is listed.
  Fact 0.111: In Romania, the Lynx (Lynx lynx) is listed.
  Fact 0.112: In Russia, the Eurasian brown bear (Ursus arctos arctos) is listed.
  Fact 0.113: In Rwanda, the Leopard (Panthera pardus) is listed.
  Fact 0.114: In Saint Vincent and the Grenadines, the Saint Vincent amazon (Amazona guildingii) is listed.
  Fact 0.115: In Serbia, the Wolf (Canis lupus lupus) is listed.
  Fact 0.116: In Serbia, the White eagle is listed as a mythical animal.
  Fact 0.117: In Serbia, the Lynx (Lynx lynx) is listed.
  Fact 0.118: In Somalia, the Leopard (Panthera pardus) is listed as the national animal.
  Fact 0.119: In South Africa, the Springbok (Antidorcas marsupialis) is listed as the national animal.
  Fact 0.120: In South Africa, the Blue crane (Anthropoides paradiseus) is listed as the national bird.
  Fact 0.121: In South Africa, the Galjoen (Dichistius capensis) is listed as the national fish.
  Fact 0.122: In South Korea, the Siberian tiger (Panthera tigris altaica) is listed.
  Fact 0.123: In South Korea, the Korean magpie (Pica (pica) sericea) is listed as the national bird.
  Fact 0.124: In Sri Lanka, the Sri Lankan junglefowl (Gallus lafayettii) is listed as the national bird.
  Fact 0.125: In Tanzania, the Giraffe (Giraffa camelopardalis) is listed.
  Fact 0.126: In Thailand, the Elephant (Elephas maximus) is listed.
  Fact 0.127: In the United Arab Emirates, the Arabian oryx (Oryx leucoryx) is listed as the national animal.
  Fact 0.128: In the United Arab Emirates, the Peregrine falcon (Falco peregrinus) is listed as the national bird.
  Fact 0.129: In the United Kingdom, the Lion (Panthera leo) is listed for the United Kingdom, England, Scotland and Wales.
  Fact 0.130: In the United Kingdom, the Bulldog (Canis lupus familiaris) is listed as Britain, called the British Bulldog.
  Fact 0.131: In the United Kingdom, the Red kite (Milvus milvus) is listed for Wales.
  Fact 0.132: In the United Kingdom, the Unicorn is listed as a mythical animal for Scotland.
  Fact 0.133: In the United Kingdom, the Y Ddraig Goch (Welsh Dragon) is listed as a mythical animal for Wales.
  Fact 0.134: In the United States, the Bald eagle (Haliaeetus leucocephalus) is listed as the national bird.
  Fact 0.135: In the United States, the American bison (Bison bison) is listed as the national mammal.

Retrieved items:
<item 1>
List of national animals
Greece Phoenix Mythical Dolphins Delphinus Guatemala Quetzal Pharomachrus mocinno Haiti Hispaniolan Trogan Priotelus roseigaster Honduras White - tailed deer
Odocoileus virginianus Hungary Turul Mythical ( most probably Falco cherrug ) Iceland Gyrfalcon Falco rusticolus India Bengal tiger ( National predator )
Panthera tigris tigris Indian peafowl ( National bird ) Pavo cristatus King cobra ( National reptile ) Ophiophagus hannah Ganges river dolphin ( National
aquatic animal ) Platanista gangetica gangetica Indian elephant ( National heritage animal ) Elephas maximus indicus Indonesia Komodo dragon ( national animal )
Varanus komodoensis Garuda ( historic national animal ) Mythical Iran Persian lion Panthera leo persica Iraq Chukar partridge Alectoris chukar Goat ( KRG )
Capra aegagrus Israel Hoopoe ( national bird ) Upupa epops Jamaica Red - billed streamertail Trochilus polytmus Japan Green pheasant ( national bird ) Phasianus
versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail (
</item 1>

<item 2>
List of national animals
Canadian Heritage . 2016 . Retrieved 1 December 2016 . Jump up ^ `` National Symbols of China '' . 123independenceday.com . Jump up ^ `` China National Symbols
'' . worldatlast.com. 2015 . Retrieved 2017 - 03 - 28 . Jump up ^ `` China Considers Red - crowned Crane for National Bird '' . www.china.org.cn . Jump up ^ ``
El cóndor , ave nacional - banrepcultural.org '' . Jump up ^ `` 16 de diciembre : Declaración del yigüirro como ave nacional de Costa Rica '' . Jump up ^ `` El
Venado Cola Blanca , Símbolo Nacional de la Fauna Silvestre '' . Jump up ^ `` Manatee Now Costa Rica 's New National Symbol '' . QCOSTARICA . Archived from the
original on 14 September 2014 . Jump up ^ Bousfield , Jonathan ( 2003 ) . Croatia . Rough Guides . p. 72 . ISBN 1843530848 .
</item 2>

<item 3>
List of national animals
Magpie robin ( national bird ) Copsychus saularis Ilish ( national fish ) Tenualosa ilisha Belarus European bison Bison bonasus Belgium Lion ( heraldic Leo
Belgicus ) Panthera leo Belize Baird 's tapir ( national animal ) Tapirus bairdii Keel - billed toucan ( national bird ) Ramphastos sulfuratus Bhutan Druk
Mythical Takin Budorcas taxicolor Brazil Rufous - bellied thrush Turdus rufiventris Cambodia Kouprey Bos sauveli Canada North American beaver ( sovereignty
animal symbol ) Castor canadensis Canadian horse ( national horse ) Equus ferus caballus China Giant panda ( national animal ) Ailuropoda melanoleuca Chinese
dragon ( national animal ) Mythical Red - crowned crane ( national bird ) Grus japonensis Democratic Republic of the Congo Okapi Okapia johnstoni Colombia
Andean condor Vultur gryphus Costa Rica Yigüirro ( national bird ) Turdus grayi White - tailed deer ( national animal ) Odocoileus virginianus West Indian
manatee ( national aquatic animal ) Trichechus manatus Croatia Pine
</item 3>

<item 4>
List of national animals
Vicugna vicugna Philippines Carabao ( national animal ) Bubalus bubalis Philippine eagle ( national bird ) Pithecophaga jefferyi Poland White - tailed eagle (
national bird ) Haliaeetus albicilla White stork ( national bird ) Ciconia ciconia European bison ( national animal ) Bison bonasus Qatar Arabian oryx Oryx
leucoryx Romania Lynx Lynx lynx Russia Eurasian brown bear Ursus arctos arctos Rwanda Leopard Panthera pardus Saint Vincent and the Grenadines Saint Vincent
amazon Amazona guildingii Serbia Wolf Canis lupus lupus White eagle Mythical Lynx Lynx lynx Somalia Leopard ( national animal ) Panthera pardus South Africa
Springbok ( national animal ) Antidorcas marsupialis Blue crane ( national bird ) Anthropoides paradiseus Galjoen ( national fish ) Dichistius capensis South
Korea Siberian tiger Panthera tigris altaica Korean magpie ( national bird ) Pica ( pica ) sericea Sri Lanka Sri Lankan junglefowl ( national bird ) Gallus
lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant
</item 4>

<item 5>
List of national animals
Danphe ( national bird ) Lophophorus impejanus Netherlands Lion ( heraldic symbol ) Panthera leo Black - tailed godwit ( national bird ) Limosa limosa New
Zealand Kiwi Apteryx sp . North Korea Chollima Mythical Norway Lion ( royal national animal ) Panthera leo White - throated dipper ( national bird ) Cinclus
cinclus Fjord horse ( national horse ) Equus ferus caballus Oman Arabian oryx ( national animal ) Oryx leucoryx Pakistan Markhor ( National animal ) Capra
falconeri Indus river dolphin ( National aquatic mammal ) Platanista indicus minor minor Chukar ( National bird ) Alectoris chukar Indus crocodile ( National
reptile ) Crocodylus palustris Shaheen falcon ( Heritage bird ) Falco peregrinus peregrinator Snow leopard ( National predator ) Panthera uncia Panama Harpy
eagle Harpia harpyja Papua New Guinea Dugong ( national marine mammal ) Dugong dugon Peru Vicuña ( national animal ) Vicugna vicugna Philippines Carabao (
national animal ) Bubalus bubalis Philippine
</item 5>

<item 6>
List of national animals
versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail ( national bird ) Motacilla alba Two - spotted ladybird ( national insect ) Adalia
bipunctata Lithuania White stork Ciconia ciconia Macedonia Lion ( in Macedonian heraldry ) Panthera leo Madagascar Zebu ( in Malagasy heraldry ) Bos primigenius
indicus Ring - tailed lemur ( national animal ) Lemur catta Malaysia Malayan tiger ( national animal ) Panthera tigris jacksoni Malta Pharaoh Hound ( national
animal ) Canis lupus familiaris ( 1 ) Moldova Aurochs ( national animal ) Bos primigenius Mauritius Dodo Raphus cucullatus Mexico Golden eagle ( national animal
) Aquila chrysaetos Xoloitzcuintli ( national dog ) Canis lupus familiaris Jaguar ( national mammal ) Panthera onca Grasshopper ( national arthropod )
Sphenarium purpurascens Vaquita ( national marine mammal ) Phocoena sinus Nepal Cow ( national animal ) Bos taurus indicus Danphe ( national bird ) Lophophorus
impejanus Netherlands Lion ( heraldic symbol
</item 6>

<item 7>
List of national animals
Jump up ^ Jon Eldridge . `` Primeval Poland : where the bison roam '' . theguardian.com . Retrieved 2016 - 10 - 10 . Jump up ^ `` Poland '' . allaboutbison.com
. Retrieved 2016 - 10 - 10 . Jump up ^ Tamra Orr ( 30 June 2008 ) . Qatar . Marshall Cavendish . p. 13 . ISBN 978 - 0 - 7614 - 2566 - 3 . Retrieved 30 July 2011
. Jump up ^ `` Animalul national - Rasul - Sapte simboluri nationale ale Romaniei mai putin cunoscute '' . 9AM . Jump up ^ `` Birobidjan , Russia Beaverton 's
sister city since 1990 '' . The City of Beaverton . Retrieved 2017 - 01 - 23 . Jump up ^ `` Rwanda State Symbols , Song , Flag , and More '' . worldatlas.com .
Retrieved 2013 - 03 - 21 .
</item 7>

<item 8>
List of national animals
List of National Animals - wikipedia List of National Animals Jump to : navigation , search This article is incomplete . Please help to improve it , or discuss
the issue on the talk page . ( June 2017 ) This is a list of national animals . National animals Country Name of animal Scientific name Pictures Ref . Algeria
Fennec fox Vulpes zerda Angola Red - crested turaco ( national bird ) Tauraco erythrolophus Anguilla Zenaida dove Zenaida aurita Antigua and Barbuda Fallow deer
( national animal ) Dama dama Frigate ( national bird ) Fregata magnificens Hawksbill turtle ( national sea creature ) Eretmochelys imbricata Argentina Rufous
hornero Furnarius rufus Australia Red kangaroo ( national animal ) Macropus rufus Emu ( national bird ) Dromaius novaehollandiae Austria Black eagle Ictinaetus
malaiensis Azerbaijan Karabakh horse Equus ferus caballus Bangladesh Royal Bengal tiger ( national animal ) Panthera tigris tigris Magpie robin ( national bird
) Copsychus saularis Ilish ( national fish )
</item 8>

<item 9>
List of national animals
bird ) Gallus lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant Elephas maximus United Arab Emirates Arabian oryx ( national animal ) Oryx
leucoryx Peregrine falcon ( national bird ) Falco peregrinus United Kingdom Lion ( United Kingdom , England , Scotland , Wales ) Panthera leo Bulldog ( Britain
as `` British Bulldog '' ) Canis lupus familiaris Red kite ( Wales ) Milvus milvus Unicorn ( Scotland ) Mythical Y Ddraig Goch ( Welsh Dragon Wales ) Mythical
United States Bald eagle ( national bird ) Haliaeetus leucocephalus American bison ( national mammal ) Bison bison See also Animals portal Lists portal State
animal List of national birds Animals as heraldic charges Floral emblem National personification References Jump up ^ `` The Fennec Fox : Algeria 's National
Animal '' . algeria.com . Retrieved 2013 - 03 - 21 . Jump up ^ `` THE NATIONAL BIRD OF ANGOLA '' . BIRDS ANGOLA . Retrieved 12 April 2016 .
</item 9>

<item 10>
List of national animals
Archived from the original on 2013 - 07 - 30 . Retrieved 2013 - 08 - 29 . Jump up ^ Minahan , James ( 2009 ) . The Complete Guide to National Symbols and
Emblems : Volume 2 . Greenwood Press . p. 908 . ISBN 0313345007 . ^ Jump up to : `` South Africa 's national symbols '' . SouthAfrica.info . Brand South Africa
. Archived from the original on 14 December 2011 . Retrieved 9 February 2012 . ^ Jump up to : `` South Korean Symbols '' . worldatlas . Retrieved 12 April 2016
. Jump up ^ `` Sri Lanka National Bird '' . Government of Sri Lanka Official Web Portal . Archived from the original on 14 March 2012 . Jump up ^ `` National
Symbols : National Animal '' . tanzania.go.tz . Tanzania Government Portal . Retrieved 14 January 2015 .
</item 10>
=== END ITEM id=9119f762f458cbb4 ===
