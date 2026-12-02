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

=== ITEM id=4f475741cf9cef37 ===
Gold sentences and facts:
Sentence 0: Important production centres today are the Hallertau in Germany ( more hop - growing area than any other country as of 2006 ) , the Yakima ( Washington ) and Willamette ( Oregon ) valleys , and western Canyon County , Idaho ( including the communities of Parma , Wilder , Greenleaf , and Notus ) . The principal production centres in the UK are in Kent ( which produces Kent Goldings hops ) , Herefordshire , and Worcestershire . Essentially all of the harvested hops are used in beer making .
  Fact 0.0: The Hallertau in Germany has more hop-growing area than any other country as of 2006.
  Fact 0.1: The Hallertau in Germany is an important hop production centre today.
  Fact 0.2: The Yakima valley in Washington is an important hop production centre today.
  Fact 0.3: The Willamette valley in Oregon is an important hop production centre today.
  Fact 0.4: Western Canyon County, Idaho is an important hop production centre today.
  Fact 0.5: Western Canyon County, Idaho includes the communities of Parma, Wilder, Greenleaf, and Notus.
  Fact 0.6: The principal hop production centres in the UK are in Kent.
  Fact 0.7: Kent produces Kent Goldings hops.
  Fact 0.8: The principal hop production centres in the UK are in Herefordshire.
  Fact 0.9: The principal hop production centres in the UK are in Worcestershire.
  Fact 0.10: Essentially all of the harvested hops are used in beer making.
Sentence 1: Hops production is concentrated in moist temperate climates , with much of the world 's production occurring near the 48th parallel north . Hop plants prefer the same soils as potatoes and the leading potato - growing states in the United States are also major hops - producing areas ; however , not all potato - growing areas can produce good hops naturally : soils in the Maritime Provinces of Canada , for example , lack the boron that hops prefer . Historically , hops were not grown in Ireland , but were imported from England . In 1752 more than 500 tons of English hops were imported through Dublin alone .
  Fact 1.0: Hops production is concentrated in moist temperate climates.
  Fact 1.1: Much of the world's hops production occurs near the 48th parallel north.
  Fact 1.2: Hop plants prefer the same soils as potatoes.
  Fact 1.3: The leading potato-growing states in the United States are also major hops-producing areas.
  Fact 1.4: Not all potato-growing areas can produce good hops naturally.
  Fact 1.5: Soils in the Maritime Provinces of Canada lack the boron that hops prefer.
  Fact 1.6: Historically, hops were not grown in Ireland.
  Fact 1.7: Historically, hops were imported into Ireland from England.
  Fact 1.8: In 1752 more than 500 tons of English hops were imported through Dublin alone.

Retrieved items:
<item 1>
Hops
Their low relative bitterness but strong aroma are often distinguishing characteristics of European - style lagers , such as Pilsener , Dunkel , and Oktoberfest
/ Märzen . In beer , they are considered aroma hops ( as opposed to bittering hops ) ; see Pilsner Urquell as a classic example of the Bohemian Pilsener style ,
which showcases noble hops . As with grapes , the location where hops are grown affects the hops ' characteristics . Much as Dortmunder beer may within the EU
be labelled `` Dortmunder '' only if it has been brewed in Dortmund , noble hops may officially be considered `` noble '' only if they were grown in the areas
for which the hop varieties ( races ) were named . Hallertau or Hallertauer -- The original German lager hop ; named after Hallertau or Holledau region in
central Bavaria . Due to susceptibility to crop disease , it was largely replaced by Hersbrucker in the 1970s and 1980s .
</item 1>

<item 2>
Hops
Jump up ^ `` On Trade Preview 2014 '' ( PDF ) . www.ontrade.co.uk . Jump up ^ `` Hop growers union of the Czech Republic '' . Czhops.cz . Retrieved 2012 - 05 -
20 . Jump up ^ `` Hop Chemistry : Homebrew Science '' . Byo.com. 2000 - 04 - 28 . Retrieved 2012 - 05 - 20 . Jump up ^ `` 9 Perennial Vegetables You Can Plant
Once , Harvest Forever ... And Never Worry About Again '' . 8 March 2017 . torageprepper.com . Retrieved 3 June 2017 . Jump up ^ Alexi Duggins ( 18 May 2015 ) .
`` ' It 's like eating a hedgerow ' : why do hop shoots cost € 1,000 a kilo ? '' . The Guardian . Retrieved 3 June 2017 . Jump up ^ Plants for a Future :
Humulus lupulus Plants for a Future . Retrieved 4 September 2012 .
</item 2>

<item 3>
Hops
In 1752 more than 500 tons of English hops were imported through Dublin alone . Important production centres today are the Hallertau in Germany ( more hop -
growing area than any other country as of 2006 ) , the Yakima ( Washington ) and Willamette ( Oregon ) valleys , and western Canyon County , Idaho ( including
the communities of Parma , Wilder , Greenleaf , and Notus ) . The principal production centres in the UK are in Kent ( which produces Kent Goldings hops ) ,
Herefordshire , and Worcestershire . Essentially all of the harvested hops are used in beer making .
</item 3>

<item 4>
Hops
Hops were then grown as far north as Aberdeen , near breweries for infrastructure convenience . According to Thomas Tusser 's 1557 Five Hundred Points of Good
Husbandry : `` The hop for his profit I thus do exalt , It strengtheneth drink and it flavoureth malt ; And being well - brewed long kept it will last , And
drawing abide , if ye draw not too fast . '' In England there were many complaints over the quality of imported hops , the sacks of which were often
contaminated by stalks , sand or straw to increase their weight . As a result , in 1603 , King James I approved an Act of Parliament banning the practice by
which `` the Subjects of this Realm have been of late years abused &c. to the Value of £ 20,000 yearly , besides the Danger of their Healths '' . Hop
cultivation was begun in the present - day United States in 1629 by English and Dutch farmers . Before prohibition , cultivation was mainly centred around New
York , California , Oregon , and Washington state .
</item 4>

<item 5>
Hops
A heating unit on the lower floor is used to dry the hops . When dry , the hops are moved to a press , a sturdy box with a plunger . Two long pieces of burlap
are laid into the hop press at right angles , the hops are poured in and compressed into bales . Hop cones contain different oils , such as lupulin , a
yellowish , waxy substance , an oleoresin , that imparts flavour and aroma to beer . Lupulin contains lupulone and humulone , which possess antibiotic
properties , suppressing bacterial growth favoring brewer 's yeast to grow . After lupulin has been extracted in the brewing process the papery cones are
discarded . Migrant labor and social impact ( edit ) Hops harvest in the Kingdom of Bohemia ( 1898 ) Hops harvest in Skåne , Sweden in 1937 The need for massed
labor at harvest time meant hop - growing had a big social impact . Around the world , the labor - intensive harvesting work involved large numbers of migrant
workers who would travel for the annual hop harvest .
</item 5>

<item 6>
Hops
461 . Jump up ^ Charles W. Bamforth ( 1998 ) . Beer : tap into the art and science of brewing . Plenum Press . p. 245 . ISBN 0 - 306 - 45797 - 0 . Jump up ^
Knight , Paul D. `` HOPS IN BEER '' . USA Hops . Hop Growers of America . Retrieved 11 June 2015 . Jump up ^ Annual Report of the Commissioner of Patents , Part
2 ; Part 4 . US Patent office . 1858 . p. 291 . ^ Jump up to : Peicanada Jump up ^ `` The London magazine , 1752 '' , page 332 Jump up ^ Summary of Reports :
Nürnberg , Germany , 14 November 2006 , International Hop Growers ' Convention : Economic Committee Jump up ^ `` NCGR - Corvallis Humulus Genetic Resources '' .
Ars-grin.gov . Retrieved 2012 - 05 - 20 . Jump up ^ Norman Moss , A Fancy to Worcesters Archived 29 September 2007 at the Wayback Machine.
</item 6>

<item 7>
Hops
Whole families would partake and live in hoppers ' huts , with even the smallest children helping in the fields . The final chapters of W. Somerset Maugham 's
Of Human Bondage and a large part of George Orwell 's A Clergyman 's Daughter contain a vivid description of London families participating in this annual hops
harvest . In England , many of those picking hops in Kent were from eastern areas of London . This provided a break from urban conditions that was spent in the
countryside . People also came from Birmingham and other Midlands cities to pick hops in the Malvern area of Worcestershire . Some photographs have been
preserved . Particularly in Kent , because of a shortage of small - denomination coin of the realm , many growers issued their own currency to those doing the
labor . In some cases , the coins issued were adorned with fanciful hops images , making them quite beautiful . In the US , Prohibition had a major impact on
hops productions , but remnants of this significant industry in West and Northwest US are still noticeable in the form of old hop kilns that survive throughout
Sonoma County , among others .
</item 7>

<item 8>
Hops
Contents ( hide ) 1 History 2 World production 2.1 Cultivation and harvest 2.2 Migrant labor and social impact 3 Chemical composition 3.1 Alpha acids 3.2 Beta
acids 3.3 Essential oils 3.4 Flavonoids 4 Brewing 5 Varieties 5.1 Breeding programs 5.2 Noble hops 6 Other uses 7 Toxicity 8 See also 9 References 10 External
links History ( edit ) The first documented hop cultivation was in 736 , in the Hallertau region of present - day Germany , although the first mention of the
use of hops in brewing in that country was 1079 . However , in a will of Pepin the Short , the father of Charlemagne , hop gardens were left to the Cloister of
Saint - Denis in 768 . Not until the 13th century did hops begin to start threatening the use of gruit for flavouring . Gruit was used when taxes were levied by
the nobility on hops . Whichever was taxed made the brewer then quickly switch to the other .
</item 8>

<item 9>
Hops
Hops - wikipedia Hops Jump to : navigation , search For other uses , see hop ( disambiguation ) . Hop flower in a hop yard in the Hallertau , Germany
Cross-section drawing of a hop Hops are the flowers ( also called seed cones or strobiles ) of the hop plant Humulus lupulus . They are used primarily as a
flavouring and stability agent in beer , to which they impart bitter , zesty , or citric flavours ; though they are also used for various purposes in other
beverages and herbal medicine . The hop plant is a vigorous , climbing , herbaceous perennial , usually trained to grow up strings in a field called a hopfield
, hop garden ( nomenclature in the South of England ) , or hop yard ( in the West Country and U.S. ) when grown commercially . Many different varieties of hops
are grown by farmers around the world , with different types used for particular styles of beer . The first documented use of hops in beer is from the 9th
century , though Hildegard of Bingen , 300 years later , is often cited as the earliest documented source .
</item 9>

<item 10>
Hops
Problems with powdery mildew and downy mildew devastated New York 's production by the 1920s , and California only produces hops on a small scale . Hop bars
were used before modern machinery was invented to make the holes for the hop poles . World production ( edit ) Hops production is concentrated in moist
temperate climates , with much of the world 's production occurring near the 48th parallel north . Hop plants prefer the same soils as potatoes and the leading
potato - growing states in the United States are also major hops - producing areas ; however , not all potato - growing areas can produce good hops naturally :
soils in the Maritime Provinces of Canada , for example , lack the boron that hops prefer . Historically , hops were not grown in Ireland , but were imported
from England . In 1752 more than 500 tons of English hops were imported through Dublin alone .
</item 10>

<item 11>
Hops are the female flower cones of the climbing perennial Humulus lupulus, used mainly to flavor and stabilize beer. Their acids add bitterness and inhibit
unwanted microbes; oils provide aroma. First cultivated in Germany by 736, hops gradually displaced herbal gruit. Commercial plants grow on trellises and are
harvested and dried; production centers include Germany, the U.S., China and the UK. Brewers use bittering, aroma or dual-purpose varieties, adding them at
different brewing stages. Noble European hops
</item 11>

<item 12>
Hops
Because pollinated seeds are undesirable for brewing beer , only female plants are grown in hop fields , thus preventing pollination . Female plants are
propagated vegetatively , and male plants are culled if plants are grown from seeds . Hop plants are planted in rows about 2 to 2.5 metres ( 7 to 8 ft ) apart .
Each spring , the roots send forth new bines that are started up strings from the ground to an overhead trellis . The cones grow high on the bine , and in the
past , these cones were picked by hand . Harvesting of hops became much more efficient with the invention of the mechanical hops separator , patented by Emil
Clemens Horst in 1909 . Harvest comes near the end of summer when the bines are pulled down and the flowers are taken to a hop house or oast house for drying .
Hop houses are two - story buildings , of which the upper story has a slatted floor covered with burlap . Here the flowers are poured out and raked even . A
heating unit on the lower floor is used to dry the hops .
</item 12>

<item 13>
Hops
Data may be shared with other brewers via BeerXML allowing the reproduction of a recipe allowing for differences in hop availability . Varieties ( edit ) Main
article : List of hop varieties This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( July 2014 ) ( Learn how and when to remove this template message ) Breeding programs ( edit )
There are many different varieties of hops used in brewing today . Historically , hops varieties were identified by geography ( such as Hallertau , Spalt , and
Tettnang from Germany ) , by the farmer who is recognized as first cultivating them ( such as Goldings or Fuggles from England ) , or by their growing habit (
e.g. , Oregon Cluster ) . Around 1900 , a number of institutions began to experiment with breeding specific hop varieties . The breeding program at Wye College
in Wye , Kent was started in 1904 and rose to prominence through the work of Prof. E.S. Salmon .
</item 13>

<item 14>
Hops
The sample at the brewery Moscow Brewing Company . Hops are usually dried in an oast house before they are used in the brewing process . Undried or `` wet ''
hops are sometimes ( since ca. 1990 ) used . The wort ( sugar - rich liquid produced from malt ) is boiled with hops before it is cooled down and yeast is added
, to start fermentation . The effect of hops on the finished beer varies by type and use , though there are two main hop types : bittering and aroma . Bittering
hops have higher concentrations of alpha acids , and are responsible for the large majority of the bitter flavour of a beer . European ( so - called `` noble ''
) hops typically average 5 -- 9 % alpha acids by weight ( AABW ) , and the newer American cultivars typically range from 8 -- 19 % AABW . Aroma hops usually
have a lower concentration of alpha acids ( ~ 5 % ) and are the primary contributors of hop aroma and ( nonbitter ) flavour . Bittering hops are boiled for a
longer period of time , typically 60 -- 90 minutes , to maximize the isomerization of the alpha acids .
</item 14>

<item 15>
Hops
ISBN 0 - 937381 - 88 - 8 . Jump up ^ Hough JS , Briggs DE , Stevens R , Young TW ( 2012 - 12 - 06 ) . Malting and Brewing Science : Volume II Hopped Wort and
Beer . Springer . pp. 867 -- . ISBN 978 - 1 - 4615 - 1799 - 3 . Jump up ^ `` Brewery History : 121 , pp. 94 - 112 '' . www.breweryhistory.com . Retrieved 2017 -
06 - 02 . Jump up ^ Capper , Allison ; Darby , Peter ( 24 March 2014 ) . `` What makes British Hops Unique in the world of Hop Growing ? '' ( PDF ) . British
Hop Association . Archived from the original ( PDF ) on 25 July 2014 . Retrieved 4 July 2014 . Jump up ^ `` History of Hops '' . British Hop Association .
Retrieved 19 July 2014 . Jump up ^ `` On Trade Preview 2014 '' ( PDF ) .
</item 15>

<item 16>
Hops
Florian Dauenhauer , of Santa Rosa in Sonoma County , became a manufacturer of hop - harvesting machines in 1940 , in part because of the hop industry 's
importance to the county . This mechanization helped destroy the local industry by enabling large - scale mechanized production , which moved to larger farms in
other areas . Dauenhauer Manufacturing remains a current producer of hop harvesting machines . Chemical composition ( edit ) In addition to water , cellulose ,
and various proteins , the chemical composition of hops consists of compounds important for imparting character to beer . Alpha acids ( edit ) Isomerization
scheme of humulone Probably the most important chemical compound within hops are the alpha acids or humulones . During wort boiling , the humulones are
thermally isomerized into iso - alpha acids or isohumulones , which are responsible for the bitter taste of beer . Beta acids ( edit ) Structure of lupulone (
beta acid ) Hops contain beta acids or lupulones sensitive to oxidative decomposition which may be detrimental to the taste of beer .
</item 16>

<item 17>
Hops
private and public breeding programs are using their stock material . Particular hop varieties are associated with beer regions and styles , for example pale
lagers are usually brewed with European ( often German , Polish or Czech ) noble hop varieties such as Saaz , Hallertau and Strissel Spalt . British ales use
hop varieties such as Fuggles , Goldings and W.G.V. North American beers often use Cascade hops , Columbus hops , Centennial hops , Willamette , Amarillo hops
and about forty more varieties as the U.S.A. have lately been the more significant breeders of new hop varieties , including dwarf hop varieties . Hops from New
Zealand , such as Pacific Gem , Motueka and Nelson Sauvin , are used in a `` Pacific Pale Ale '' style of beer with increasing production in 2014 . Noble hops (
edit ) Mature hops growing in a hop yard in Germany The term `` noble hops '' traditionally refers to varieties of hops which are low in bitterness and high in
aroma . They are the European cultivars or races Hallertau , Tettnanger , Spalt , and Saaz .
</item 17>

<item 18>
Hops
, Agricultural research Service , U.S. Department of Agriculture Jump up ^ `` Herefordshire Through Time - Welcome '' . Smr.herefordshire.gov.uk . Retrieved
2012 - 05 - 24 . Jump up ^ Food and Agriculture Organization of the United Nations ( FAO ) . FAOSTAT Archived 13 July 2011 at the Wayback Machine ... Rome ,
Italy : Food and Agriculture Organization of the United Nations ( FAO ) . Jump up ^ `` Humulus lupulus L. common hop '' . USDA Plants database . Retrieved 2013
- 09 - 13 . Jump up ^ Keegstra , Kenneth ( 2010 - 10 - 01 ) . `` Plant Cell Walls '' . Plant Physiology. 154 ( 2 ) : 483 -- 486 . doi : 10.1104 / pp. 110.161240
. ISSN 1532 - 2548 . PMC 2949028 . PMID 20921169 . Jump up ^ C.C. Ainsworth ( 15 Jun 1999 ) . Sex Determination in Plants .
</item 18>

<item 19>
Hops
Essentially all of the harvested hops are used in beer making . Early season hop growth in a hop yard in the Yakima River Valley of Washington with Mount Adams
in the distance Hop producing country 2012 hop output in tonnes ( t ) Germany 34,434 United States 27,782 China 11,000 Czech Republic 4,338 Poland 2,206 North
Korea 2,000 Albania 1,650 United Kingdom 1,650 Slovenia 1,338 Cultivation and harvest ( edit ) A superstructure of overhead wires supports strings that in turn
support bines Although hops are grown in most of the continental United States and Canada , cultivation of hops for commercial production requires a particular
environment . As hops are a climbing plant , they are trained to grow up trellises made from strings or wires that support the plants and allow them
significantly greater growth with the same sunlight profile . In this way , energy that would have been required to build structural cells is also freed for
crop growth . The hop plant 's reproduction method is that male and female flowers develop on separate plants , although occasionally a fertile individual will
develop which contains both male and female flowers .
</item 19>

<item 20>
Hops
Whichever was taxed made the brewer then quickly switch to the other . In Britain , hopped beer was first imported from Holland around 1400 , yet hops were
condemned as late as 1519 as a `` wicked and pernicious weed '' . In 1471 , Norwich , England , banned use of the plant in the brewing of ale ( `` beer '' was
the name for fermented malt liquors bittered with hops ; only in recent times are the words often used as synonyms ) . In Germany , using hops was also a
religious and political choice in the early 16th century . There was no tax on hops to be paid on the Catholic church , unlike on gruit , for which the
Protestant preferred hopped beer . Hops used in England were imported from France , Holland and Germany with import duty paid for those ; it was not until 1524
that hops were first grown in the southeast of England ( Kent ) when they were introduced as an agricultural crop by Dutch farmers . Therefore , in the hop
industry there are many words which originally were Dutch words ( see oast house ) . Hops were then grown as far north as Aberdeen , near breweries for
infrastructure convenience .
</item 20>
=== END ITEM id=4f475741cf9cef37 ===

=== ITEM id=3dc0dd0efacb652c ===
Gold sentences and facts:
Sentence 0: Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
  Fact 0.0: Leycesteria is a genus of flowering plants.
  Fact 0.1: Leycesteria is in the honeysuckle family Caprifoliaceae.
  Fact 0.2: Leycesteria is native to temperate Asia in the Himalaya.
  Fact 0.3: Leycesteria is native to southwestern China.
Sentence 1: Anigozanthos is a small genus of Australian plants in the Bloodwort family Haemodoraceae.
  Fact 1.0: Anigozanthos is a small genus of Australian plants.
  Fact 1.1: Anigozanthos is in the Bloodwort family Haemodoraceae.

Retrieved items:
<item 1>
Leycesteria formosa
Leycesteria formosa (Himalayan honeysuckle, flowering nutmeg, Himalaya nutmeg or pheasant berry) is a deciduous shrub in the family Caprifoliaceae, native to
the Himalaya and southwestern China.

 It is considered a noxious invasive species in Australia, New Zealand, the neighboring islands of Micronesia, and some other places.
</item 1>

<item 2>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 2>

<item 3>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 3>

<item 4>
Forests of Australia
Australia has many forests of importance due to significant features, despite being one of the driest continents.

 Australia has approximately 123 million hectares of native forest, which represents about 16% of Australia's land area.

 The majority of Australia's trees are hardwoods, typically eucalypts, rather than softwoods like pine.

 While softwoods dominate some native forests, their total area is judged insufficient to constitute a major forest type in Australia's National Forest
Inventory.

 The Forests Australia website provides up-to-date information on Australia's forests.

 Detailed information on Australia's forests is available from Australia's State of the Forests Reports that are published every five years.
</item 4>

<item 5>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 5>

<item 6>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 6>

<item 7>
Leycesteria
Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
</item 7>

<item 8>
Lycoris radiata
Lycoris radiata, known as red spider lily, red magic lily, or equinox flower, is a plant in the amaryllis family, Amaryllidaceae, subfamily Amaryllidoideae.

 Originally from China, Korea and Nepal, it was introduced into Japan and from there to the United States and elsewhere.

 It is considered naturalized in Seychelles and in the Ryukyu Islands.

 It flowers in the late summer or autumn, often in response to heavy rainfall.

 The common name hurricane lily refers to this characteristic, as do other common names, such as resurrection lily; these may be used for the genus as a whole.
</item 8>

<item 9>
Nepenthes tenax
Nepenthes tenax ( ; from Latin: "tenax" "tenacious") is a lowland species of tropical pitcher plant native to northern Queensland, Australia.

 It is the third "Nepenthes" species recorded from the continent and its second endemic species.

 "Nepenthes tenax" is closely related to the two other Australian "Nepenthes" species: "N. mirabilis" and "N. rowaniae".
</item 9>

<item 10>
Anigozanthos manglesii
Anigozanthos manglesii, commonly known as the red-and-green kangaroo paw, Mangles kangaroo paw, Kurulbrang(Noongar) is a plant species endemic to Western
Australia, and the floral emblem of that state.
</item 10>

<item 11>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 11>

<item 12>
Anigozanthos humilis
Anigozanthos humilis is a species of "Anigozanthos" in the family Haemodoraceae, known as common cat's paw or catspaw.

 This flowering perennial plant is endemic to Southwest Australia and widespread in its open forests.
</item 12>

<item 13>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 13>

<item 14>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 14>

<item 15>
Anigozanthos flavidus
Anigozanthos flavidus is a species of plant found in Southwest Australia.

 It is member of the Haemodoraceae family.

 It is commonly known as the tall, yellow, or evergreen, kangaroo paw.

 The specific epithet, "flavidus", refers to the yellow flowers of this plant.
</item 15>

<item 16>
Anigozanthos preissii
Anigozanthos preissii, the Albany cat's paw, is a herbaceous plant species in the family Haemodoraceae, endemic to Western Australia.
</item 16>

<item 17>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 17>

<item 18>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 18>

<item 19>
Common brown leafhopper
The common brown leafhopper, "Orosius orientalis" (Matsumura) (Hemiptera: Cicadellidae) is one of the most common species of Australian leafhoppers with a very
wide host range.

 It is an important vector of several viruses and phytoplasmas worldwide.

 In Australia, phytoplasmas vectored by "O. orientalis" cause a range of economically important diseases including legume little leaf, tomato big bud, lucerne
witches broom, potato purple top wilt, Australian lucerne and is a possible vector of Australian grapevine yellows.

 "O. orientalis" also transmits Tobacco yellow dwarf virus (TYDV genus Mastrevirus, family Geminiviridae) to beans, causing bean summer death disease and to
tobacco, causing tobacco yellow dwarf disease.
</item 19>

<item 20>
Anigozanthos
Anigozanthos is a small genus of Australian plants in the Bloodwort family Haemodoraceae.

 The 11 species and several subspecies are commonly known as kangaroo paw and catspaw depending on the shape of their flowers.

 A further species, previously identified as "Anigozanthos fuliginosus" and commonly known as the black kangaroo paw, has been transferred to its own monotypic
genus and is now known as "Macropidia fuliginosa".
</item 20>
=== END ITEM id=3dc0dd0efacb652c ===

=== ITEM id=88d63ad6d1f8422a ===
Gold sentences and facts:
Sentence 0: Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother . Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New '' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti .
  Fact 0.0: Tracy McConnell is better known as 'The Mother'.
  Fact 0.1: Tracy McConnell is the title character from the CBS television sitcom How I Met Your Mother.
  Fact 0.2: The sitcom is narrated by Future Ted.
  Fact 0.3: The sitcom tells the story of how Ted Mosby met The Mother.
  Fact 0.4: Tracy McConnell appears in 8 episodes.
  Fact 0.5: Tracy McConnell's episodes run from 'Lucky Penny' to 'The Time Travelers'.
  Fact 0.6: Tracy McConnell appears as an unseen character in those episodes.
  Fact 0.7: Tracy McConnell was first seen fully in 'Something New'.
  Fact 0.8: Tracy McConnell was promoted to a main character in season 9.
  Fact 0.9: The Mother is played by Cristin Milioti.

Retrieved items:
<item 1>
The Mother (How I Met Your Mother)
A petition was started , aiming to rewrite and reshoot the finale . The petition has over 20,000 signatures and considerable online news coverage . On April 5 ,
2014 , Carter Bays announced on Twitter that an alternate ending would be included on the Season 9 DVD . No new material was shot for this scene . In the
alternate ending , the mother is still living when Ted is telling the story in 2030 . Notes ( edit ) Jump up ^ The Mother celebrates her 21st birthday on the
day that `` Pilot '' is set . The pilot is set on September 19 , 2005 . References ( edit ) ^ Jump up to : Debnath , Neela ( 7 September 2014 ) . `` How I Met
Your Mother alternative finale leaks online ahead of DVD release '' . The Independent . Retrieved 15 February 2015 . Jump up ^ Kreps , Daniel ( September 6 ,
2014 ) . `` Watch the Happier ' How I Met Your Mother ' Alternate Ending '' . Rolling Stone .
</item 1>

<item 2>
The Mother (How I Met Your Mother)
In the video , future Ted is heard saying , `` ... When I think how lucky I am to wake up next to your mom every morning , I ca n't help but be amazed how easy
it all really was ... '' , indirectly stating that The Mother is alive . The video ends right after the train passes at Farhampton station and credits start
rolling , implying that Ted never went back to Robin as he lived a successful married life with Tracy Mosby . Contents ( hide ) 1 Casting 2 Character history
2.1 Name 3 Death 4 Notes 5 References Casting ( edit ) During its first eight seasons , the successful sitcom How I Met Your Mother often hinted at the unseen
character of The Mother . Well - known actresses often made guest appearances on the show . Many fans expected that another would play one of the most - wanted
roles in Hollywood , but creators Carter Bays and Craig Thomas wanted an unknown .
</item 2>

<item 3>
The Mother (How I Met Your Mother)
In the season 8 episode `` Band or DJ ? , '' Ted runs into Cindy on the subway and tells her that the band Barney and Robin hired to play at their wedding
cancelled at the last minute . The end result of the encounter is that Cindy 's ( now ex - ) roommate 's band plays at Barney and Robin 's wedding . The Mother
is first shown meeting Louis in `` How Your Mother Met Me '' as she is left to carry the band equipment while the now - lead band member Darren talks to his
fans . Later at MacLaren 's Pub , she tells him she 's not yet ready to date . Louis asks her to give him a call if she changes her mind and they begin dating
not long after . The Mother meets all of Ted 's best friends ( Barney , Lily , Marshall and Robin ) before she meets him . The Mother is responsible for
convincing Barney to pursue Robin , as revealed through a flashback in `` Platonish '' . In `` The Locket '' , Tracy meets Lily on a train journey .
</item 3>

<item 4>
The Mother (How I Met Your Mother)
Rolling Stone . Retrieved November 16 , 2014 . ( hide ) How I Met Your Mother Episodes Season 1 Season 2 Season 3 Season 4 Season 5 Season 6 Season 7 Season 8
Season 9 Characters Ted Mosby Marshall Eriksen Lily Aldrin Barney Stinson Robin Scherbatsky The Mother ( Tracy McConnell ) Soundtracks How I Met Your Music
Related articles Awards and nominations The Bro Code Cheerleader effect `` Nothing Suits Me Like a Suit '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Mother_(How_I_Met_Your_Mother)&oldid=802354471 '' Categories : How I Met Your Mother characters Fictional
characters introduced in 2013 Fictional female musicians Hidden categories : Pages using deprecated image syntax Pages using infobox character with unknown
parameters Talk Contents About Wikipedia Español Italiano Magyar Tiếng Việt Edit links This page was last edited on 25 September 2017 , at 17 : 03 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 4>

<item 5>
The Mother (How I Met Your Mother)
https://twitter.com/CarterBays/status/452299544995184640 Jump up ^ James , Lauren ( April 5 , 2014 ) . `` ' How I Met Your Mother ' May Get Alternate Ending
After Petition , Says Carter Bays '' . Contact Music . Retrieved July 7 , 2014 . Jump up ^ Kreps , Daniel ( September 6 , 2014 ) . `` Watch the Happier ' How I
Met Your Mother ' Alternate Ending '' . Rolling Stone . Retrieved November 16 , 2014 .
</item 5>

<item 6>
The Mother (How I Met Your Mother)
The Mother ( How I Met Your Mother ) - wikipedia The Mother ( How I Met Your Mother ) Jump to : navigation , search Tracy McConnell How I Met Your Mother
character The Mother appearing in `` The Locket '' First appearance `` Lucky Penny ( unseen ) '' `` Something New '' ( seen ) Last appearance `` Last Forever ''
Created by Carter Bays Craig Thomas Portrayed by Cristin Milioti Information Aliases The Mother Gender Female Spouse ( s ) Ted Mosby Significant other ( s ) Max
( deceased former boyfriend ) Louis ( ex-boyfriend ) Children Penny Mosby ( daughter , born in 2015 , played by Lyndsy Fonseca ) Luke Mosby ( son , born in 2017
, played by David Henrie ) Nationality American Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I
Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother .
</item 6>

<item 7>
The Mother (How I Met Your Mother)
Death ( edit ) See also : Last Forever In the series finale , it is revealed that six years prior to Ted telling the story to his children , Tracy died in 2024
from an undisclosed illness . In the finale the characters do not directly state that the mother is dead . Ted says that she `` became sick '' and his children
saying that she has been `` gone '' for six years . Many fans expressed considerable disappointment to The Mother 's death . Milioti cried when she learned her
character was supposed to die , but came to accept the ending was what the writers had planned from the beginning . Bill Kuchman from Popculturology said that
The Mother was `` an amazing character '' and that `` over the course of this final season HIMYM made us care about Tracy . Kuchman said that `` asking fans to
drop all of that with a simple line about The Mother getting sick and passing away was a very difficult request '' , that the finale `` advanced too quickly ''
and that `` HIMYM was a victim of its own success on this issue '' . A petition was started , aiming to rewrite and reshoot the finale .
</item 7>

<item 8>
The Mother (How I Met Your Mother)
Jump up ^ `` Pilot '' . How I Met Your Mother . Season 1 . Episode 1 . September 19 , 2005 . CBS . ^ Jump up to : Kuchman , Bill ( April 4 , 2014 ) . `` ' How I
Met Your Mother ' ' Last Forever ' Recap : A Divisive Finale and What It Means for ' HIMYM ' '' . Retrieved July 7 , 2014 . Jump up ^ Rullo , Samantha ( 10
March 2014 ) . `` What is The Mother 's Name on ' How I Met Your Mother ' ? Episode Title Might Hold the Secret '' . Retrieved July 7 , 2014 . Jump up ^ ``
HIMYM Tomatometer Watch : Series Finale Currently Rotten - Majority of critics disappointed by ' Last Forever ' '' . Rotten Tomatoes. April 2 , 2014 . Retrieved
April 3 , 2014 .
</item 8>

<item 9>
The Mother (How I Met Your Mother)
Rolling Stone . Jump up ^ MacGregor , Rachel ( September 23 , 2014 ) . `` 8 reasons why How I Met Your Mother should 've used its alternative ending '' . Metro
UK . Jump up ^ Stransky , Tanner ( 2013 - 05 - 13 ) . `` ' How I Met Your Mother ' : Burning questions about the mother '' . Entertainment Weekly . ^ Jump up to
: Fallon , Kevin ( 2013 - 05 - 14 ) . `` ' How I Met Your Mother ' Mother Revealed : Meet Cristin Milioti '' . The Daily Beast . Jump up ^ Fallon , Kevin ( 2015
- 11 - 03 ) . `` How Cristin Milioti Met ' Fargo ' -- And Left ' How I Met Your Mother ' Behind '' . The Daily Beast . ^ Jump up to : `` How Your Mother Met Me
'' . How I Met Your Mother . Season 9 . Episode 16 . January 27 , 2014 . Jump up ^ `` Pilot '' . How I Met Your Mother .
</item 9>

<item 10>
The Mother (How I Met Your Mother)
In a flashforward in `` The Lighthouse '' , Ted proposes to the Mother at the top of the lighthouse near Farhampton Inn . She immediately accepts . In another
flashfoward in `` Unpause '' , the Mother is revealed to be pregnant with their second child , Luke , in the year 2017 . She goes into labor while she and Ted
are staying at Farhampton . Name ( edit ) The Mother 's real name is not revealed until the series finale , `` Last Forever '' . When Ted meets her at the
Farhampton train station , she reveals that her name is Tracy McConnell . In the season 1 episode `` Belly Full of Turkey '' , Ted meets a stripper named Tracy
and says `` ... that , kids , is the true story of how I met your mother '' . The children react in surprise and appear to believe Ted before he admits he is
joking , which led some fans to correctly guess that The Mother 's name is Tracy .
</item 10>

<item 11>
The Mother (How I Met Your Mother)
She declines Louis ' proposal and leaves his cottage , going to check in at Farhampton Inn . On her room 's balcony , she plays the ukulele and sings `` La Vie
en Rose '' . Ted hears her singing from his room next door . In `` Gary Blauman '' , Ted and the Mother are on their first date . Ted picks her up at her New
York City apartment and they proceed to walk to a Scottish - Mexican fusion restaurant for dinner . On the way there , Ted is telling her a story when they
nearly have a run - in with Louis . She says that she is in the `` weirdest place on earth '' right now and that it is too soon for her to be dating . Ted walks
her back to her apartment . They say goodnight and Ted begins to walk away . The Mother then stops him and asks him to finish the story he was telling her .
When the story is over , they say goodnight again . The Mother takes a step towards Ted and they kiss for the first time , before deciding to carry on their
date .
</item 11>

<item 12>
The Mother (How I Met Your Mother)
Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New
'' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti . The story of how Ted met The Mother is the framing device behind
the series ; many facts about her are revealed throughout the series , including the fact that Ted once unwittingly owned her umbrella before accidentally
leaving it behind in her apartment . Ted and The Mother meet at the Farhampton train station following Barney Stinson and Robin Scherbatsky 's wedding ; this
scene is shown in `` Last Forever '' , the series finale . The Mother 's death from an unspecified terminal illness in 2024 , also revealed in the series finale
, received a mixed reaction from fans . An alternate ending was released in the ninth season DVD . In the alternate ending , Tracy Mosby is still living when
Ted is telling the story in 2030 .
</item 12>

<item 13>
The Mother (How I Met Your Mother)
In `` The Locket '' , Tracy meets Lily on a train journey . In `` Bass Player Wanted '' , the Mother picks up a hitchhiking Marshall , carrying his son Marvin ,
on her way to Farhampton Inn . On their way , it is revealed that the Mother is a bass player in the band , that is scheduled to play at the wedding reception .
But the band 's leader , Darren , forced her to quit . The Mother ultimately decides to confront Darren and retake the band . She ends up alone at the bar , and
while practicing a speech to give Darren , Darren walks up to her furious the groom 's best man punched him for `` no reason . '' Amused by this , the Mother
laughs , and Darren quits the band in anger . In `` How Your Mother Met Me '' , it is shown that after this incident , the Mother returns to Louis ' summer
cottage not far from the Farhampton Inn where she has been staying for the duration of the wedding weekend . As she walks in the door , Louis proposes to her ,
but she goes outside to think about it for a few minutes .
</item 13>

<item 14>
The Mother (How I Met Your Mother)
After they start talking , Mitch encourages her to pursue her dreams . The Mother expresses her desire to end poverty by taking up economics in college . On his
first day of teaching as Professor Mosby , as seen in the season 4 finale `` The Leap '' , he is seen in front of the classroom of students , one of which
Future Ted says is the titular mother . But in the first episode of season 5 , `` Definitions '' , it is revealed that he was actually in the wrong classroom --
Economics instead of Architecture . At the same time in `` How Your Mother Met Me '' , the Mother sits her first session in Economics 305 and meets another
graduate student named Cindy ( Rachel Bilson ) , whom she offers to move in with her as her roommate . They see Ted enter the room , but when he announces the
subject , The Mother thinks she is in the wrong room and runs off . She heads back to the room after seeing Ted scramble to his actual classroom . Later , in ``
Girls Versus Suits '' , Ted dates Cindy , not knowing that her roommate is his future wife .
</item 14>

<item 15>
The Mother (How I Met Your Mother)
Throughout the episode , Ted notes that Cindy had spent most of their first date talking jealously about her roommate . When in Cindy and the mother 's
apartment he picks up many of The Mother 's belongings , attempting to show how compatible he and Cindy are ( thinking the items are Cindy 's ) and glimpses the
mother 's foot as she disappears into her room after taking a shower . Ted finds out at this time that she plays bass guitar in a band . Ted forgets to take the
yellow umbrella with him when he goes out and Future Ted mentions , `` this is how your mother got her yellow umbrella back . '' In `` How Your Mother Met Me ''
, it is revealed that , after Ted left the apartment , the Mother had discovered the umbrella and , upon going to question Cindy , finds her in a state . As she
tried to console her , Cindy said that she was a much better match for Ted , and began to lovingly list all of the reasons that Ted would find the mother
attractive , before spontaneously kissing her , revealing that her jealousy towards her roommate was actually a crush .
</item 15>

<item 16>
The Mother (How I Met Your Mother)
Using Anne Hathaway and Amy Adams as examples , Thomas said that `` We did n't want it to be a big famous star because we did n't want the wider audience to
have associations with whatever actress this would be ... The whole idea is that Ted 's never seen this woman before , so it better feel that way to the
audience '' , similar to how Cobie Smulders being cast as Robin Scherbatsky had `` kept the show alive '' when it began . Bays and Thomas also did not want a
large casting call . They chose Cristin Milioti after seeing her on 30 Rock and Once ; her musical ability was also helpful , as The Mother had been described
as a band member . After competing for the role against at least two others , Milioti filmed her first scene -- for the last episode of season 8 -- having never
watched How I Met Your Mother ; she recalled , `` I had ignorance on my side . So I did n't know what it meant . '' Milioti learned of the character 's
importance only after binge watching the show during the summer .
</item 16>

<item 17>
The Mother (How I Met Your Mother)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
The Mother (How I Met Your Mother)
Character history ( edit ) The Mother was born on September 19 , 1984 . The Mother , joined by her roommate Kelly awaits the arrival of her boyfriend Max only
to receive a call informing her of his death . After the funeral service , she returns to the apartment to open Max 's last gift to her -- a ukulele . The
Mother spends the next few years grieving the passing of the man she believes was her one true love . In `` Wait for It '' , it is revealed that the short story
of how they met involved her yellow umbrella . In `` No Tomorrow '' , Ted finds the umbrella at a club and takes it home after attending a St. Patrick 's Day
party which she also attended , as it had been two and a half years since the death of Max , her late boyfriend . She is still grieving , but her roommate Kelly
encourages her to go out and date again , bringing her to the same bar where Ted and Barney are celebrating . The two women run into Mitch , her old orchestra
instructor ; The Mother offers to give Mitch her cello for his work at a school and they head to her apartment .
</item 18>

<item 19>
The Mother (How I Met Your Mother)
While this incident made Cindy realise that she is a lesbian , it also made the Mother decide to go back into dating , as the kiss was her first in a long time
. Some time after this , a man named Darren approaches The Mother and is welcomed into her band named Superfreakonomics . Darren gradually takes over the band .
In the season 6 opener `` Big Days '' it is revealed Ted meets his future wife `` the day of '' the wedding at which he is the best man . In the episode ``
False Positive '' Robin asks Ted to be her future best man , should she ever get married . In the episode `` Challenge Accepted '' , it is revealed that Ted
meets the mother of his children the day of Barney 's wedding . In the last episode of season 7 , `` The Magician 's Code '' it is shown that Barney will marry
Robin , and Ted will meet the mother `` the day of '' their wedding . On the premiere of season 8 , Ted 's wife appears after Barney and Robin 's wedding ,
outside at the `` Farhampton '' station while holding a yellow umbrella and her bass guitar .
</item 19>

<item 20>
Tracy McConnell, “the Mother” in *How I Met Your Mother*, is played by Cristin Milioti and becomes a main character in season nine. A musician and economics
student, she meets Ted’s friends before meeting Ted at Barney and Robin’s wedding in 2013; they later marry and have Penny and Luke. Her name is revealed in the
finale, which also establishes that she dies of an unspecified illness in 2024. The DVD alternate ending leaves her alive in 203
</item 20>
=== END ITEM id=88d63ad6d1f8422a ===

=== ITEM id=784abc7e4165225f ===
Gold sentences and facts:
Sentence 0: In September, The Fader published an interview with CupcakKe, which she discussed her new album that would address "rape, and everything else".
  Fact 0.0: The Fader published an interview with CupcakKe in September.
  Fact 0.1: In the interview, CupcakKe discussed her new album.
  Fact 0.2: CupcakKe's new album would address "rape, and everything else".
Sentence 1: The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.
  Fact 1.0: The Fader, stylized as The FADER, is a New York City-based music magazine.
  Fact 1.1: The Fader was launched in 1999.
  Fact 1.2: The Fader was launched by Rob Stone and Jon Cohen.
  Fact 1.3: The Fader covers music, style and culture.
Sentence 2:  It was the first print publication to be released on iTunes.
  Fact 2.0: The Fader was the first print publication to be released on iTunes.

Retrieved items:
<item 1>
Sculptural Pursuit
Sculptural Pursuit was a quarterly art/literary magazine published by Hammer & Pen Productions, a Denver, Colorado publishing company.

 The magazine focuses on sculpture, its collectors and enthusiasts, but painting and poetry are also frequently featured.
</item 1>

<item 2>
State (magazine)
State.ie (formerly State Magazine) is an Irish website and formerly a monthly music magazine, which launched in April 2008 and ceased to print in January 2009
having published a total of ten issues.

 The magazine continues online and was voted Best Music Site in 2008 and Best Web Publication in 2010 in the Irish Web Awards.

 Originally the concept of the magazine involved a hard copy of which there was a charge to purchase, however after six issues it was decided to make the
magazine's content free both online and in print.

 The first issue, April 2008, appeared on Irish shelves on 6 March 2008 and featured Michael Stipe of R.E.M. on the cover.

 This immediately garnered comparisons between the new magazine's similarities with "Hot Press" who featured Stipe on their cover at the same time, a move
widely thought to be an attempt by Hot Press to stifle State's status as a serious 'alternative' to the more established local magazine.

 At a price of €5.50, "State" charged €2 more than "Hot Press".
</item 2>

<item 3>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 3>

<item 4>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 4>

<item 5>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 5>

<item 6>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 6>

<item 7>
Rap-Up
Rap-Up is a magazine launched in 2001 by founder Devin Lazerine.

 The publication was originally a website devoted to hip hop, until Lazerine decided to pitch the possibility of a magazine to several publishers.

 The magazine is focused on the hip hop and R&B aspect of the music industry, and predominantly features interviews with artists, actors and other entertainers.

 Issued quarterly, the magazine's target audience was the 14 to 28 demographic, although the demographic has become older over time.
</item 7>

<item 8>
Scott Poulson-Bryant
Scott Poulson-Bryant is an award-winning American journalist and author.

 One of the co-founding editors of Vibe magazine in 1992 (and the editor who gave the magazine its name), Poulson-Bryant's journalism, profiles, reviews, and
essays have appeared in such publications as the "New York Times", "the Village Voice", "Rolling Stone", "Spin", "Essence", "Ebony", and "The Source".

 He is the author of "HUNG: A Meditation on the Measure of Black Men in America" (published by Doubleday Books in 2006) and a novel called "The VIPs".
</item 8>

<item 9>
The Fader
The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.

 It was the first print publication to be released on iTunes.
</item 9>

<item 10>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 10>

<item 11>
High Octane Cult
High Octane Cult is a United States and Japan greatest hits compilation featuring every single The Cult had released at the time, with the additional "Beauty's
on the Street" and "In the Clouds".

 It was released by The Cult's then record company Beggars Banquet Records without The Cult's participation.

 In the years since its release, singer Ian Astbury and guitarist Billy Duffy have occasionally been vocal about their dislike of this release, with Astbury
calling it "sad" on their official website in 2006.

 Beggars Banquet had planned on using handmade drawings by Ian Astbury for the album's artwork, but when the drawings were lost, the record company subsequently
replaced it with less than stellar car photos, and the band photo from The Cult's "Sonic Temple" record was used in the jacket sleeve, along with a short bio
about the band, which guitarist Billy Duffy publicly expressed his disapproval about.
</item 11>

<item 12>
Paper (magazine)
Paper, stylized as PAPER, is a New York City-based independent magazine focusing on fashion, popular culture, nightlife, music, art and film.

 Past cover models include Kim Kardashian, Demi Lovato, Katy Perry, Miley Cyrus, Prince, CL, and Jennifer Lopez.
</item 12>

<item 13>
Lady Churchill's Rosebud Wristlet
Lady Churchill's Rosebud Wristlet (LCRW) is a twice-yearly small press zine published by Small Beer Press, edited by Gavin Grant and Kelly Link.

 It contains an eclectic mix of fiction, poetry, and nonfiction, with an emphasis on speculative fiction, fantasy or slipstream.

 Link, Karen Joy Fowler, and Ursula K. Le Guin are among the most prominent of writers who have published in "LCRW".
</item 13>

<item 14>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 14>

<item 15>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 15>

<item 16>
Insurgent49
Insurgent49 was an alternative monthly newspaper based in Anchorage, Alaska.

 It was initially established as a website, which was updated weekly.

 The first online edition was published April 1, 2005; the first print edition was published October 2005.

 The paper continued print publication through the March issue, but reverted to online publication only as of the April 2006 edition.

 At the 2006 Alaska Press Club Conference, the paper received several awards.
</item 16>

<item 17>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 17>

<item 18>
Audacious (CupcakKe album)
In September, The Fader published an interview with CupcakKe, which she discussed her new album that would address "rape, and everything else".
</item 18>

<item 19>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 19>

<item 20>
Elysia Crampton Presents: Demon City
Elysia Crampton Presents: Demon City is the second studio album by American electronic musician Elysia Crampton.

 It consists of a series of collaborations with fellow underground and queer electronic artists and has been described as an "epic poem" by its creator.

 It was released on July 22, 2016, on Break World Records.
</item 20>
=== END ITEM id=784abc7e4165225f ===
