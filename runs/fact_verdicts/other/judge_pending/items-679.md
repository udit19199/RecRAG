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

=== ITEM id=6ab4a9a0ca51efcd ===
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
Because pollinated seeds are undesirable for brewing beer , only female plants are grown in hop fields , thus preventing pollination . Female plants are
propagated vegetatively , and male plants are culled if plants are grown from seeds . Hop plants are planted in rows about 2 to 2.5 metres ( 7 to 8 ft ) apart .
Each spring , the roots send forth new bines that are started up strings from the ground to an overhead trellis . The cones grow high on the bine , and in the
past , these cones were picked by hand . Harvesting of hops became much more efficient with the invention of the mechanical hops separator , patented by Emil
Clemens Horst in 1909 . Harvest comes near the end of summer when the bines are pulled down and the flowers are taken to a hop house or oast house for drying .
Hop houses are two - story buildings , of which the upper story has a slatted floor covered with burlap . Here the flowers are poured out and raked even . A
heating unit on the lower floor is used to dry the hops .
</item 1>

<item 2>
Hops
Hops were then grown as far north as Aberdeen , near breweries for infrastructure convenience . According to Thomas Tusser 's 1557 Five Hundred Points of Good
Husbandry : `` The hop for his profit I thus do exalt , It strengtheneth drink and it flavoureth malt ; And being well - brewed long kept it will last , And
drawing abide , if ye draw not too fast . '' In England there were many complaints over the quality of imported hops , the sacks of which were often
contaminated by stalks , sand or straw to increase their weight . As a result , in 1603 , King James I approved an Act of Parliament banning the practice by
which `` the Subjects of this Realm have been of late years abused &c. to the Value of £ 20,000 yearly , besides the Danger of their Healths '' . Hop
cultivation was begun in the present - day United States in 1629 by English and Dutch farmers . Before prohibition , cultivation was mainly centred around New
York , California , Oregon , and Washington state .
</item 2>

<item 3>
Hops
Hops - wikipedia Hops Jump to : navigation , search For other uses , see hop ( disambiguation ) . Hop flower in a hop yard in the Hallertau , Germany
Cross-section drawing of a hop Hops are the flowers ( also called seed cones or strobiles ) of the hop plant Humulus lupulus . They are used primarily as a
flavouring and stability agent in beer , to which they impart bitter , zesty , or citric flavours ; though they are also used for various purposes in other
beverages and herbal medicine . The hop plant is a vigorous , climbing , herbaceous perennial , usually trained to grow up strings in a field called a hopfield
, hop garden ( nomenclature in the South of England ) , or hop yard ( in the West Country and U.S. ) when grown commercially . Many different varieties of hops
are grown by farmers around the world , with different types used for particular styles of beer . The first documented use of hops in beer is from the 9th
century , though Hildegard of Bingen , 300 years later , is often cited as the earliest documented source .
</item 3>

<item 4>
Hops
Data may be shared with other brewers via BeerXML allowing the reproduction of a recipe allowing for differences in hop availability . Varieties ( edit ) Main
article : List of hop varieties This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( July 2014 ) ( Learn how and when to remove this template message ) Breeding programs ( edit )
There are many different varieties of hops used in brewing today . Historically , hops varieties were identified by geography ( such as Hallertau , Spalt , and
Tettnang from Germany ) , by the farmer who is recognized as first cultivating them ( such as Goldings or Fuggles from England ) , or by their growing habit (
e.g. , Oregon Cluster ) . Around 1900 , a number of institutions began to experiment with breeding specific hop varieties . The breeding program at Wye College
in Wye , Kent was started in 1904 and rose to prominence through the work of Prof. E.S. Salmon .
</item 4>

<item 5>
Hops
Whichever was taxed made the brewer then quickly switch to the other . In Britain , hopped beer was first imported from Holland around 1400 , yet hops were
condemned as late as 1519 as a `` wicked and pernicious weed '' . In 1471 , Norwich , England , banned use of the plant in the brewing of ale ( `` beer '' was
the name for fermented malt liquors bittered with hops ; only in recent times are the words often used as synonyms ) . In Germany , using hops was also a
religious and political choice in the early 16th century . There was no tax on hops to be paid on the Catholic church , unlike on gruit , for which the
Protestant preferred hopped beer . Hops used in England were imported from France , Holland and Germany with import duty paid for those ; it was not until 1524
that hops were first grown in the southeast of England ( Kent ) when they were introduced as an agricultural crop by Dutch farmers . Therefore , in the hop
industry there are many words which originally were Dutch words ( see oast house ) . Hops were then grown as far north as Aberdeen , near breweries for
infrastructure convenience .
</item 5>

<item 6>
Hops
They often have inferior aromatic properties , as the aromatic compounds evaporate off during the boil . The degree of bitterness imparted by hops depends on
the degree to which alpha acids are isomerized during the boil , and the impact of a given amount of hops is specified in International Bitterness Units .
Unboiled hops are only mildly bitter . On the other hand , the nonbitter flavour and aroma of hops come from the essential oils , which evaporate during the
boil . Aroma hops are typically added to the wort later to prevent the evaporation of the essential oils , to impart `` hop taste '' ( if during the final 30
minutes of boil ) or `` hop aroma '' ( if during the final 10 minutes , or less , of boil ) . Aroma hops are often added after the wort has cooled and while the
beer ferments , a technique known as `` dry hopping '' , which contributes to the hop aroma . Farnesene is a major component in some hops . The composition of
hop essential oils can differ between varieties and between years in the same variety , having a significant influence on flavour and aroma .
</item 6>

<item 7>
Hops
Problems with powdery mildew and downy mildew devastated New York 's production by the 1920s , and California only produces hops on a small scale . Hop bars
were used before modern machinery was invented to make the holes for the hop poles . World production ( edit ) Hops production is concentrated in moist
temperate climates , with much of the world 's production occurring near the 48th parallel north . Hop plants prefer the same soils as potatoes and the leading
potato - growing states in the United States are also major hops - producing areas ; however , not all potato - growing areas can produce good hops naturally :
soils in the Maritime Provinces of Canada , for example , lack the boron that hops prefer . Historically , hops were not grown in Ireland , but were imported
from England . In 1752 more than 500 tons of English hops were imported through Dublin alone .
</item 7>

<item 8>
Hops
Their low relative bitterness but strong aroma are often distinguishing characteristics of European - style lagers , such as Pilsener , Dunkel , and Oktoberfest
/ Märzen . In beer , they are considered aroma hops ( as opposed to bittering hops ) ; see Pilsner Urquell as a classic example of the Bohemian Pilsener style ,
which showcases noble hops . As with grapes , the location where hops are grown affects the hops ' characteristics . Much as Dortmunder beer may within the EU
be labelled `` Dortmunder '' only if it has been brewed in Dortmund , noble hops may officially be considered `` noble '' only if they were grown in the areas
for which the hop varieties ( races ) were named . Hallertau or Hallertauer -- The original German lager hop ; named after Hallertau or Holledau region in
central Bavaria . Due to susceptibility to crop disease , it was largely replaced by Hersbrucker in the 1970s and 1980s .
</item 8>

<item 9>
Hops
A heating unit on the lower floor is used to dry the hops . When dry , the hops are moved to a press , a sturdy box with a plunger . Two long pieces of burlap
are laid into the hop press at right angles , the hops are poured in and compressed into bales . Hop cones contain different oils , such as lupulin , a
yellowish , waxy substance , an oleoresin , that imparts flavour and aroma to beer . Lupulin contains lupulone and humulone , which possess antibiotic
properties , suppressing bacterial growth favoring brewer 's yeast to grow . After lupulin has been extracted in the brewing process the papery cones are
discarded . Migrant labor and social impact ( edit ) Hops harvest in the Kingdom of Bohemia ( 1898 ) Hops harvest in Skåne , Sweden in 1937 The need for massed
labor at harvest time meant hop - growing had a big social impact . Around the world , the labor - intensive harvesting work involved large numbers of migrant
workers who would travel for the annual hop harvest .
</item 9>

<item 10>
Hops
Whole families would partake and live in hoppers ' huts , with even the smallest children helping in the fields . The final chapters of W. Somerset Maugham 's
Of Human Bondage and a large part of George Orwell 's A Clergyman 's Daughter contain a vivid description of London families participating in this annual hops
harvest . In England , many of those picking hops in Kent were from eastern areas of London . This provided a break from urban conditions that was spent in the
countryside . People also came from Birmingham and other Midlands cities to pick hops in the Malvern area of Worcestershire . Some photographs have been
preserved . Particularly in Kent , because of a shortage of small - denomination coin of the realm , many growers issued their own currency to those doing the
labor . In some cases , the coins issued were adorned with fanciful hops images , making them quite beautiful . In the US , Prohibition had a major impact on
hops productions , but remnants of this significant industry in West and Northwest US are still noticeable in the form of old hop kilns that survive throughout
Sonoma County , among others .
</item 10>

<item 11>
Hops
In 1752 more than 500 tons of English hops were imported through Dublin alone . Important production centres today are the Hallertau in Germany ( more hop -
growing area than any other country as of 2006 ) , the Yakima ( Washington ) and Willamette ( Oregon ) valleys , and western Canyon County , Idaho ( including
the communities of Parma , Wilder , Greenleaf , and Notus ) . The principal production centres in the UK are in Kent ( which produces Kent Goldings hops ) ,
Herefordshire , and Worcestershire . Essentially all of the harvested hops are used in beer making .
</item 11>

<item 12>
Hops
ISBN 0 - 937381 - 88 - 8 . Jump up ^ Hough JS , Briggs DE , Stevens R , Young TW ( 2012 - 12 - 06 ) . Malting and Brewing Science : Volume II Hopped Wort and
Beer . Springer . pp. 867 -- . ISBN 978 - 1 - 4615 - 1799 - 3 . Jump up ^ `` Brewery History : 121 , pp. 94 - 112 '' . www.breweryhistory.com . Retrieved 2017 -
06 - 02 . Jump up ^ Capper , Allison ; Darby , Peter ( 24 March 2014 ) . `` What makes British Hops Unique in the world of Hop Growing ? '' ( PDF ) . British
Hop Association . Archived from the original ( PDF ) on 25 July 2014 . Retrieved 4 July 2014 . Jump up ^ `` History of Hops '' . British Hop Association .
Retrieved 19 July 2014 . Jump up ^ `` On Trade Preview 2014 '' ( PDF ) .
</item 12>

<item 13>
Hops
Essentially all of the harvested hops are used in beer making . Early season hop growth in a hop yard in the Yakima River Valley of Washington with Mount Adams
in the distance Hop producing country 2012 hop output in tonnes ( t ) Germany 34,434 United States 27,782 China 11,000 Czech Republic 4,338 Poland 2,206 North
Korea 2,000 Albania 1,650 United Kingdom 1,650 Slovenia 1,338 Cultivation and harvest ( edit ) A superstructure of overhead wires supports strings that in turn
support bines Although hops are grown in most of the continental United States and Canada , cultivation of hops for commercial production requires a particular
environment . As hops are a climbing plant , they are trained to grow up trellises made from strings or wires that support the plants and allow them
significantly greater growth with the same sunlight profile . In this way , energy that would have been required to build structural cells is also freed for
crop growth . The hop plant 's reproduction method is that male and female flowers develop on separate plants , although occasionally a fertile individual will
develop which contains both male and female flowers .
</item 13>

<item 14>
Hops
461 . Jump up ^ Charles W. Bamforth ( 1998 ) . Beer : tap into the art and science of brewing . Plenum Press . p. 245 . ISBN 0 - 306 - 45797 - 0 . Jump up ^
Knight , Paul D. `` HOPS IN BEER '' . USA Hops . Hop Growers of America . Retrieved 11 June 2015 . Jump up ^ Annual Report of the Commissioner of Patents , Part
2 ; Part 4 . US Patent office . 1858 . p. 291 . ^ Jump up to : Peicanada Jump up ^ `` The London magazine , 1752 '' , page 332 Jump up ^ Summary of Reports :
Nürnberg , Germany , 14 November 2006 , International Hop Growers ' Convention : Economic Committee Jump up ^ `` NCGR - Corvallis Humulus Genetic Resources '' .
Ars-grin.gov . Retrieved 2012 - 05 - 20 . Jump up ^ Norman Moss , A Fancy to Worcesters Archived 29 September 2007 at the Wayback Machine.
</item 14>

<item 15>
Hops
Toxicity ( edit ) Dermatitis sometimes results from harvesting hops . Although few cases require medical treatment , an estimated 3 % of the workers suffer some
type of skin lesions on the face , hands , and legs . Hops are toxic to dogs . See also ( edit ) Beer portal Gruit , an old - fashioned herb mixture used for
bittering and flavouring beer , popular before the extensive use of hops Mugwort , a herb historically used as a bitter in beer production Oast house , a
building designed for drying hops Rhamnus prinoides , a plant whose leaves are used in the Ethiopian variety of mead called tej Humulus lupulus , the hop plant
References ( edit ) Jump up ^ `` University of Minnesota Libraries : The Transfer of Knowledge . Hops - ' ' Humulus lupulus ' ' '' . Lib.umn.edu. 2008 - 05 - 13
. Retrieved 2012 - 05 - 20 . ^ Jump up to : Schönberger C , Kostelecky T ( 16 May 2012 ) . `` 125th Anniversary Review : The Role of Hops in Brewing '' .
</item 15>

<item 16>
Hops
Contents ( hide ) 1 History 2 World production 2.1 Cultivation and harvest 2.2 Migrant labor and social impact 3 Chemical composition 3.1 Alpha acids 3.2 Beta
acids 3.3 Essential oils 3.4 Flavonoids 4 Brewing 5 Varieties 5.1 Breeding programs 5.2 Noble hops 6 Other uses 7 Toxicity 8 See also 9 References 10 External
links History ( edit ) The first documented hop cultivation was in 736 , in the Hallertau region of present - day Germany , although the first mention of the
use of hops in brewing in that country was 1079 . However , in a will of Pepin the Short , the father of Charlemagne , hop gardens were left to the Cloister of
Saint - Denis in 768 . Not until the 13th century did hops begin to start threatening the use of gruit for flavouring . Gruit was used when taxes were levied by
the nobility on hops . Whichever was taxed made the brewer then quickly switch to the other .
</item 16>

<item 17>
Hops
Before this period , brewers used a `` gruit '' , composed of a wide variety of bitter herbs and flowers , including dandelion , burdock root , marigold ,
horehound ( the old German name for horehound , Berghopfen , means `` mountain hops '' ) , ground ivy , and heather . Early documents include mention of a hop
garden in the will of Charlemagne 's father , Pepin III . Hops are also used in brewing for their antibacterial effect over less desirable microorganisms and
for purported benefits including balancing the sweetness of the malt with bitterness and a variety of flavours and aromas . Historically , traditional herb
combinations for beers were believed to have been abandoned when beers made with hops were noticed to be less prone to spoilage .
</item 17>

<item 18>
Hops
Jump up ^ `` On Trade Preview 2014 '' ( PDF ) . www.ontrade.co.uk . Jump up ^ `` Hop growers union of the Czech Republic '' . Czhops.cz . Retrieved 2012 - 05 -
20 . Jump up ^ `` Hop Chemistry : Homebrew Science '' . Byo.com. 2000 - 04 - 28 . Retrieved 2012 - 05 - 20 . Jump up ^ `` 9 Perennial Vegetables You Can Plant
Once , Harvest Forever ... And Never Worry About Again '' . 8 March 2017 . torageprepper.com . Retrieved 3 June 2017 . Jump up ^ Alexi Duggins ( 18 May 2015 ) .
`` ' It 's like eating a hedgerow ' : why do hop shoots cost € 1,000 a kilo ? '' . The Guardian . Retrieved 3 June 2017 . Jump up ^ Plants for a Future :
Humulus lupulus Plants for a Future . Retrieved 4 September 2012 .
</item 18>

<item 19>
Hops
private and public breeding programs are using their stock material . Particular hop varieties are associated with beer regions and styles , for example pale
lagers are usually brewed with European ( often German , Polish or Czech ) noble hop varieties such as Saaz , Hallertau and Strissel Spalt . British ales use
hop varieties such as Fuggles , Goldings and W.G.V. North American beers often use Cascade hops , Columbus hops , Centennial hops , Willamette , Amarillo hops
and about forty more varieties as the U.S.A. have lately been the more significant breeders of new hop varieties , including dwarf hop varieties . Hops from New
Zealand , such as Pacific Gem , Motueka and Nelson Sauvin , are used in a `` Pacific Pale Ale '' style of beer with increasing production in 2014 . Noble hops (
edit ) Mature hops growing in a hop yard in Germany The term `` noble hops '' traditionally refers to varieties of hops which are low in bitterness and high in
aroma . They are the European cultivars or races Hallertau , Tettnanger , Spalt , and Saaz .
</item 19>

<item 20>
Hops
The sample at the brewery Moscow Brewing Company . Hops are usually dried in an oast house before they are used in the brewing process . Undried or `` wet ''
hops are sometimes ( since ca. 1990 ) used . The wort ( sugar - rich liquid produced from malt ) is boiled with hops before it is cooled down and yeast is added
, to start fermentation . The effect of hops on the finished beer varies by type and use , though there are two main hop types : bittering and aroma . Bittering
hops have higher concentrations of alpha acids , and are responsible for the large majority of the bitter flavour of a beer . European ( so - called `` noble ''
) hops typically average 5 -- 9 % alpha acids by weight ( AABW ) , and the newer American cultivars typically range from 8 -- 19 % AABW . Aroma hops usually
have a lower concentration of alpha acids ( ~ 5 % ) and are the primary contributors of hop aroma and ( nonbitter ) flavour . Bittering hops are boiled for a
longer period of time , typically 60 -- 90 minutes , to maximize the isomerization of the alpha acids .
</item 20>
=== END ITEM id=6ab4a9a0ca51efcd ===

=== ITEM id=a4f3f765e4e8afce ===
Gold sentences and facts:
Sentence 0: Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.
  Fact 0.0: Warrel Dane was born on March 7, 1969.
  Fact 0.1: Warrel Dane is the lead singer of the band Sanctuary.
  Fact 0.2: Sanctuary is an American power metal band.
Sentence 1: Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.
  Fact 1.0: Roy Sætre Khantatat was born on March 12, 1970.
  Fact 1.1: Roy Sætre Khantatat is a Norwegian singer-songwriter.

Retrieved items:
<item 1>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 1>

<item 2>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 2>

<item 3>
Faraz Anwar (film)
Faraz Anwar – Documentary is a 2005 documentary film directed and produced by Haroon Sheikh.

 The documentary film follows the experience of Faraz Anwar, lead guitarist and vocalist of the Pakistani progressive rock band Mizraab, in the music industry.

 The documentary was released on November, 2005, by Poison Wood Productions.
</item 3>

<item 4>
John Warhola
John Warhola (May 31, 1925 – December 24, 2010) played a pivotal role in maintaining the legacy of his younger brother, pop artist Andy Warhol, assigned
responsibility by their father on his deathbed to ensure that Andy attended college and serving as a trustee of the Andy Warhol Foundation for the Visual Arts
after his brother's death in 1987.

 Warhola oversaw the establishment of The Andy Warhol Museum in Pittsburgh and the Andy Warhol Museum of Modern Art in Medzilaborce, Slovakia.
</item 4>

<item 5>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 5>

<item 6>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 6>

<item 7>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 7>

<item 8>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 8>

<item 9>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 9>

<item 10>
Dreaming Neon Black
This has been confirmed by Warrel himself in an older interview.

 The spoken word samples from the tracks "Ophidian" and "Forever" are from the Clive Barker movie, "Lord of Illusions".
</item 10>

<item 11>
Cody B. Ware
Cody Morgan Verdecias (born September 4,1988), better known by his stage name Cody B. Ware is an American Rapper, Songwriter and A&R from Queens, New York who
works on hip-hop and black metal.

 He is a member of the Queens-Based music collective World's Fair.

 Verdecias is a child of interracial parents and he is of half-Afro-Rican and half-Jewish descent.

 According to Verdecias, Bad Rabbits "blessed" him with the stage name Cody B. Ware after Retired Pro Wrestler Koko B. Ware.

 Verdecias says that growing up, his musical influences in hip-hop were Nas, Andre 3000, Big Pun, Khujo Goodie of Goodie Mob and he was also inspired by rock
artists such as Daryl Palumbo of Glassjaw and Jacob Bannon of Converge.
</item 11>

<item 12>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 12>

<item 13>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 13>

<item 14>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
</item 14>

<item 15>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 15>

<item 16>
Dreaming Neon Black
Dreaming Neon Black is the third full-length album released by Seattle progressive metal band Nevermore, and was released through Century Media in 1999.

 Unlike its predecessor, "The Politics of Ecstasy", this album is very emotional and contains many slower, ballad-type songs.

 It is also notable that "Dreaming Neon Black" is a concept album of sorts.

 According to Nevermore's lead singer, Warrel Dane, "it's a very simple story about a man who slowly goes insane after losing a woman that he was very close to.

 Progressive levels of insanity are expressed in the songs, he goes through phases of denial and self-blame, blaming God, then denouncing God.

 The ending is a little...tragic, a little depressing.

 Shakesperian.

 Everybody dies, it's all happy."

, which may be based on an event in the life of Dane.

 Supposedly, his old girlfriend left him when she joined a religious cult and was never heard from again, and he began having nightmares of her crying out to
him as she drowned.

 This has been confirmed by Warrel himself in an older interview.
</item 16>

<item 17>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 17>

<item 18>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 18>

<item 19>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=a4f3f765e4e8afce ===

=== ITEM id=2f773b038cf52cad ===
Gold sentences and facts:
Sentence 0: Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.
  Fact 0.0: Semyon Aronovich Gershgorin was born on August 24, 1901.
  Fact 0.1: Semyon Aronovich Gershgorin died on May 30, 1933.
  Fact 0.2: Semyon Aronovich Gershgorin was Soviet.
  Fact 0.3: Semyon Aronovich Gershgorin was born in Pruzhany, Belarus, Russian Empire.
  Fact 0.4: Semyon Aronovich Gershgorin was a mathematician.
Sentence 1:  He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after him.
  Fact 1.0: Semyon Aronovich Gershgorin was a mathematician.
  Fact 1.1: Semyon Aronovich Gershgorin was noted for his work on the decidability of various algebraic groups.
  Fact 1.2: Malcev algebras are generalisations of Lie algebras.
  Fact 1.3: Malcev algebras are named after Semyon Aronovich Gershgorin.

Retrieved items:
<item 1>
Goffman (disambiguation)
Erving Goffman (1922–1982) was a Canadian sociologist
</item 1>

<item 2>
Gene Mako
His father, Bartholomew Mako (Hungarian: "Makó Bertalan" ), graduated from the Budapest Academy of Fine Arts in 1914.

 He started to work as a draftsman for his mentor Viktor Madarász.

 He was an avid soccer player himself.

 He fought in World War I.

 After the war, he left Hungary with his wife, Georgina Elizabeth Farkas Mako (Hungarian: "Makó Farkas Erzsébet Georgina" ) and only son, traveling first to
Italy, then stopping for three years in Buenos Aires, Argentina, before settling in Los Angeles, California.

 There he created works for public places like churches, libraries and post offices.

 Gene attended to the Glendale High School and the University of Southern California although he was offered a Hungarian University Scholarship in the meantime.

 He quit before graduation.
</item 2>

<item 3>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 3>

<item 4>
Nikolay Mitrofanovich Krylov
Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11,
1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical
physics.
</item 4>

<item 5>
Alexander Artemev
Alexander Vladimirovich "Sasha" Artemev (Russian: Александр Владимирович "Саша" Артемьев , Belarusian: Аляксандр Уладзіміравіч Арцем'еў ; born August 29, 1985)
is a retired American artistic gymnast.

 Artemev was a member of the bronze medal-winning U.S. team at the 2008 Olympic Games.

 He is the 2006 all-around U.S. national champion.

 Known for his ability on pommel horse, he is the 2007 and 2008 U.S. national champion on the pommel horse and won the bronze medal on the event at the 2006
World Championships.
</item 5>

<item 6>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 6>

<item 7>
Nicolai V. Krylov
Bellman equations), which were examined with stochastic methods.

 This led to the Evans-Krylov theory, for which he received with Lawrence C. Evans in 2004 the Leroy P. Steele Prize of the American Mathematical Society (for
work done simultaneously and independently by both Krylov and Evans).

 They proved the second order differentiability (Hölder continuity of the second derivative) of the solutions of convex, completely nonlinear, second order
elliptical partial differential equations and thus the existence of "classical solutions" (Theorem of Evans-Krylov).

 He was in 1978 at Helsinki and in 1986 at Berkeley an Invited Speaker for the ICM.

 He received the Humboldt Research Award in 2001.

 In 1993 he was elected a member of the American Academy of Arts and Sciences (1993).

 He should not be confused with the mathematician Nikolay M. Krylov.
</item 7>

<item 8>
Nicolai V. Krylov
Nicolai Vladimirovich Krylov (Russian: Никола́й Влади́мирович Крыло́в ; born 5 June 1941) is a Russian mathematician specializing in partial differential
equations, particularly stochastic partial differential equations and diffusion processes.

 Krylov studied at Lomonosov University, where he in 1966 under E. B. Dynkin attained a doctoral candidate title (similar to a PhD) and in 1973 a Russian
doctoral degree (somewhat more prestigious than a PhD).

 He taught from 1966 to 1990 at the Lomonosov University and is since 1990 a professor at the University of Minnesota.

 At the beginning of his career (starting from 1963) he, in collaboration with Dynkin, worked on nonlinear stochastic control theory, making advances in the
study of convex, nonlinear partial equations of 2nd order ("i.e." Bellman equations), which were examined with stochastic methods.
</item 8>

<item 9>
Anna Aglatova
Anna Khachaturovna Aglatova (Russian: Анна Хачатуровна Аглатова ) is a Russian soprano singer who was born in Kislovodsk and by 2004 joined the singing
department of the Gnessin State Musical College.

 Prior to it, she was a recipient of the "Sergei Leiferkus grant" from the Vladimir Spivakov Fund and in 2005 made her first public appearance at the Bolshoi
Theatre.

 Her career there, have not started with ease since her father didn't want her to work for Bolshoi.

 In 2003, she was a recipient of the first prize at the Bella voce International Competition and the same year participated at both the Christmas Festival at
Düsseldorf and the fourteenth annual Chaliapin Season at Mineralnye Vody.

 She also was a participant for "Irina Arkhipova Fund" and was a part of the Novosibirsk Opera and Ballet Theatre.
</item 9>

<item 10>
Gorgias Press
Gorgias Press is an academic publisher of books and journals covering a range of religious and language studies that include Syriac language, Eastern
Christianity, Ancient Near East, Arabic and Islam, Early Christianity, Judaism, and more.

 Gorgias Press was founded in 2001 by George Kiraz, and is based in Piscataway, New Jersey.

 Authors include Sebastian Brock, Clinton Bennett, David C. Parker, Andrei Orlov, Iain Torrance, Philip Khuri Hitti, George Percy Badger, Ignatius Zakka I Iwas,
Ignatius Afram I Barsoum, Ignatius Elias III, Carl Brockelmann, Aziz Suryal Atiya, and William Hatch.
</item 10>

<item 11>
Anatoly Fomenko
Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at
Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.

 He is author of a pseudoscientific theory known as New Chronology.

 He is also a member of the Russian Academy of Natural Sciences (1991).
</item 11>

<item 12>
Pavel Iustinovich Marikovsky
Pavel Iustinovich Marikovsky (Russian: Павел Иустинович Мариковский ; July 28, 1912 – November 10, 2008) was a Russian entomologist, arachnologist, and popular
science author known for his research in ants and the insect fauna of Kazakhstan and Central Asia, as well as over 60 popular science books, which made him one
of the most popular science promoters of the former Soviet Union.

 His 1954 monograph "Tarantula and Karakurt" ("Тарантул и Каракурт ") is still used by zoologists, and his most popular general science books include "For the
Young Entomologist", "In Talas Alatau" and "Across the Semirechye".

 He served in the Great Patriotic War (the Eastern Front of World War II), earning several honors including Order of the Red Star, Order of the Patriotic War,
and Order of the Badge of Honour.
</item 12>

<item 13>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 13>

<item 14>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 14>

<item 15>
New Chronology (Fomenko)
The New Chronology is a pseudohistorical theory which argues that the conventional chronology of Middle Eastern and European history is fundamentally flawed,
and that events attributed to the civilizations of the Roman Empire, Ancient Greece and Ancient Egypt actually occurred during the Middle Ages, more than a
thousand years later.

 The central concepts of the New Chronology are derived from the ideas of Russian scholar Nikolai Morozov (1854–1946), although work by French scholar Jean
Hardouin (1646–1729) can be viewed as an earlier predecessor.

 However, the New Chronology is most commonly associated with Russian mathematician Anatoly Fomenko (born 1945), although published works on the subject are
actually a collaboration between Fomenko and several other mathematicians.

 The concept is most fully explained in "History: Fiction or Science?"

, originally published in Russian.
</item 15>

<item 16>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 16>

<item 17>
Anatoly Lunacharsky
Anatoly Vasilyevich Lunacharsky (Russian: Анато́лий Васи́льевич Лунача́рский , , 23 November [O.S. 11 November] 1875 – 26 December 1933) was a Russian Marxist
revolutionary and the first Soviet People's Commissar of Education responsible for culture and education.

 He was active as an art critic and journalist throughout his career.
</item 17>

<item 18>
Lawrence A. Gordon
Lawrence A. Gordon is the EY Alumni Professor of Managerial Accounting and Information Assurance at the University of Maryland’s Robert H. Smith School of
Business.

 He is also an Affiliate Professor in the University of Maryland Institute for Advanced Computer Studies.

 Dr. Gordon earned his Ph.D. in Managerial Economics from Rensselaer Polytechnic Institute.

 An internationally known scholar in the areas of managerial accounting (often called management accounting) and cybersecurity economics, Dr. Gordon's research
focuses on such issues as economic aspects of information security (including cybersecurity or computer security), corporate performance measures, cost
management systems, and capital investments.

 He is the author of approximately 100 articles, published in such journals as The Accounting Review, ACM Transactions on Information and System Security,
Communications of the ACM, Journal of Financial and Quantitative Analysis, Journal of Computer Security, MIS Quarterly, Accounting, Organizations and Society,
and the Journal of Accounting and Public Policy.

 Dr. Gordon's current research emphasizes the importance of applying concepts from economics and managerial accounting to an information-based economy.

 Dr.
</item 18>

<item 19>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 19>

<item 20>
François Englert
François Baron Englert (] ; born 6 November 1932) is a Belgian theoretical physicist and 2013 Nobel prize laureate (shared with Peter Higgs).

 He is Professor emeritus at the Université libre de Bruxelles (ULB) where he is member of the Service de Physique Théorique.

 He is also a Sackler Professor by Special Appointment in the School of Physics and Astronomy at Tel Aviv University and a member of the Institute for Quantum
Studies at Chapman University in California.

 He was awarded the 2010 J. J. Sakurai Prize for Theoretical Particle Physics (with Gerry Guralnik, C. R. Hagen, Tom Kibble, Peter Higgs, and Robert Brout), the
Wolf Prize in Physics in 2004 (with Brout and Higgs) and the High Energy and Particle Prize of the European Physical Society (with Brout and Higgs) in 1997 for
the mechanism which unifies short and long range interactions by generating massive gauge vector bosons.

 He has made contributions in statistical physics, quantum field theory, cosmology, string theory and supergravity.
</item 20>
=== END ITEM id=2f773b038cf52cad ===

=== ITEM id=9da8d6c2a7169030 ===
Gold sentences and facts:
Sentence 0: Like many of Marivaux's , "La Surprise de l'amour" makes use of stock characters from the Commedia dell'arte.
  Fact 0.0: Like many of Marivaux's plays, La Surprise de l'amour makes use of stock characters from the Commedia dell'arte.
  Fact 0.1: Many of Marivaux's plays make use of stock characters from the Commedia dell'arte.
Sentence 1:  In this play, Arlequin and Columbine are featured.
  Fact 1.0: In La Surprise de l'amour, Arlequin is featured.
  Fact 1.1: In La Surprise de l'amour, Columbine is featured.
Sentence 2: Harlequin ( ; Italian: "Arlecchino" ] , French: "Arlequin" ] , Old French "Harlequin") is the best-known of the "zanni" or comic servant characters from the Italian "Commedia dell'arte".
  Fact 2.0: Harlequin is the best-known of the zanni, the comic servant characters from the Italian Commedia dell'arte.
  Fact 2.1: Harlequin is called Arlecchino in Italian.
  Fact 2.2: Harlequin is called Arlequin in French.
  Fact 2.3: Harlequin is called Harlequin in Old French.

Retrieved items:
<item 1>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 1>

<item 2>
Armand Castelmary
Armand Castelmary, real name Comte Armand de Castan, born Toulouse 16 August 1834, died New York City 10 February 1897, was a French operatic bass.

 He created roles in three major premieres at the Paris Opera – Don Diego in "L'Africaine" by Meyerbeer (1865), the Monk in Verdi's "Don Carlos" (1867), and
Horatio in Ambroise Thomas's "Hamlet" (1868).

 Castelmary also appeared at opera houses in England and the United States, and died onstage at the Metropolitan Opera House, New York, during a performance of
"Martha" by Friedrich von Flotow.
</item 2>

<item 3>
Pagliacci
Pagliacci (] ; literal translation, "Clowns") is an Italian opera in a prologue and two acts, with music and libretto by Ruggero Leoncavallo.

 It is the only Leoncavallo opera that is still widely performed.

 Opera companies have frequently staged "Pagliacci" with "Cavalleria rusticana" by Mascagni, a double bill known colloquially as 'Cav and Pag'.
</item 3>

<item 4>
Comedienne (film)
Comedienne (Russian: Комедиантка , "Komediantka " ) is a 1923 Soviet silent romantic drama directed by Aleksandr Ivanovsky.
</item 4>

<item 5>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 5>

<item 6>
Arlecchino (opera)
Arlecchino, "oder Die Fenster" ("Harlequin, or The Windows", is a one-act opera with spoken dialog by Ferruccio Busoni, with a libretto in German, composed in
1913.

 He completed the music for the opera while living in Zurich in 1916.

 It is a number opera written in neo-classical style and includes ironic allusions to operatic conventions and situations typical of the late 18th and early
19th centuries.

 It even includes a parody of a duel.
</item 6>

<item 7>
Felix the Cat
Felix the Cat is a funny-animal cartoon character created in the silent film era.

 The anthropomorphic black cat with his black body, white eyes, and giant grin, coupled with the surrealism of the situations in which his cartoons place him,
combine to make Felix one of the most recognized cartoon characters in film history.

 Felix was the first character from animation to attain a level of popularity sufficient to draw movie audiences.
</item 7>

<item 8>
Commedia dell'arte
Commedia dell'arte (] , comedy of the profession) was an early form of professional theatre, originating from Italy, that was popular in Europe from the 16th
through the 18th century.

 "Commedia dell'arte" also is known as "commedia alla maschera", "commedia improvviso", and "commedia dell'arte all'improvviso".

 "Commedia" is a form of theatre characterized by masked "types" which began in Italy in the 16th century and was responsible for the advent of actresses
(Isabella Andreini) and improvised performances based on sketches or scenarios.

 A "commedia", such as "The Tooth Puller", is both scripted and improvised.

 Characters' entrances and exits are scripted.

 A special characteristic of "commedia dell'arte" are the "lazzi".

 A "lazzo" is a joke or "something foolish" or "witty".

 Another characteristic of "commedia dell'arte" is pantomime, which is mostly used by the character Arlecchino (Harlequin).
</item 8>

<item 9>
Gilles (stock character)
Gilles (] )—sometimes Gille—is a stock character of French farce and Commedia dell'Arte.

 He enjoyed his greatest vogue in 18th-century France, in entertainments both at the fairgrounds of the capital and in private and public theaters, though his
origins can be traced back to the 17th century and, possibly, the century previous.

 A "zanni", or comic servant, he is a type of bungling clown, stupid, credulous, and lewd—a character that shares little, problematically, with the sensitive
figure in Watteau's famous portrait that, until the latter half of the 20th century, bore his name alone.

 Gilles fades from view in the 19th century, to persist in the 20th and 21st as the Belgian Gilles of Binche Carnival.
</item 9>

<item 10>
Uncle Samuel
Uncle Samuel is a one-act comic opera with a libretto by Arthur Law and music by George Grossmith.

 It was first produced at the Opera Comique on 3 May 1881 to 8 October 1881, as companion piece to "Patience".

 The piece also toured from December 1887 to June 1888 as a companion piece to "H.M.S. Pinafore".
</item 10>

<item 11>
Pierrot lunaire (book)
Pierrot lunaire: rondels bergamasques ("Moonstruck Pierrot: bergamask rondels") is a collection of fifty poems published in 1884 by the Belgian poet Albert
Giraud (born Emile Albert Kayenburgh), who is usually associated with the Symbolist Movement.

 The protagonist of the cycle is Pierrot, the comic servant of the French Commedia dell'Arte and, later, of Parisian boulevard pantomime.

 The early 19th-century Romantics, Théophile Gautier most notably, had been drawn to the figure by his Chaplinesque pluckiness and pathos, and by the end of the
century, especially in the hands of the Symbolists and Decadents, Pierrot had evolved into an alter-ego of the artist, particularly of the so-called poète
maudit.

 He became the subject of numerous compositions, theatrical, literary, musical, and graphic.
</item 11>

<item 12>
Il disco volante
Il disco volante is a 1964 Italian comic science fiction film with mockumentary elements directed by Tinto Brass and starring Alberto Sordi.

 The film features the renowned comedian in four distinct roles as a dim-witted Carabinieri "brigadiere", a cheesepairing accountant, a decadent count, and an
alcoholic priest.

 Involving characters from different social strata, "Il disco volante" is effectively a satire of the Italian society, particularly the people of Brass's
adopted home province Veneto.
</item 12>

<item 13>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 13>

<item 14>
Columbina
Columbina (in Italian Colombina, meaning "little dove"; in French and English Colombine) is a stock character in the "Commedia dell'Arte".

 She is Harlequin's mistress, a comic servant playing the tricky slave type, and wife of Pierrot.

 Rudlin and Crick use the Italian spelling Colombina in "Commedia dell'arte: A Handbook for Troupes".
</item 14>

<item 15>
Tartaglia (commedia dell'arte)
Tartaglia is a dainty character in the Commedia dell'arte.

 He is farsighted and with a minor stutter (hence his name; cf. Spanish tartamudear), he is usually classed as one of the group of old characters (vecchio) who
appears in many scenarios as one of the lovers (innamorati).

 His social status varies; he is sometimes a bailiff, lawyer, notary or chemist.

 Dramatist Carlo Gozzi turned him into a statesman, and so he remained thereafter.

 Tartaglia wears a large felt hat, an enormous cloak, oversized boots, a long sword, a giant moustache and a cardboard nose.

 He usually represents the lower working class but at times the middle or upper class in the commedia dell'arte.

 In the opera "Le maschere" by Mascagni, one of the characters is Tartaglia, a stuttering servant.
</item 15>

<item 16>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 16>

<item 17>
Harlequin
Harlequin ( ; Italian: "Arlecchino" ] , French: "Arlequin" ] , Old French "Harlequin") is the best-known of the "zanni" or comic servant characters from the
Italian "Commedia dell'arte".

 The role is traditionally believed to have been introduced by Zan Ganassa in the late 16th century, and was definitively popularized by the Italian actor
Tristano Martinelli in Paris in 1584–1585 and became a stock character after Martinelli's death in 1630.
</item 17>

<item 18>
Pedrolino
Pedrolino is a "primo zanni", or comic servant, of the "Commedia dell'Arte"; the name is a hypocorism of "Pedro" (Peter), via the suffix "-lino".

 The character made its first appearance in the last quarter of the 16th century, apparently as the invention of the actor with whom the role was to be long
identified, Giovanni Pellesini.

 Contemporary illustrations suggest that his white blouse and trousers constituted "a variant of the typical "zanni" suit", and his Bergamasque dialect marked
him as a member of the "low" rustic class.

 But if his costume and social station were without distinction, his dramatic role was certainly not: as a multifaceted "first" "zanni", his character was—and
still is—rich in comic incongruities.
</item 18>

<item 19>
La Surprise de l'amour
Like many of Marivaux's , "La Surprise de l'amour" makes use of stock characters from the Commedia dell'arte.

 In this play, Arlequin and Columbine are featured.
</item 19>

<item 20>
Niccolò Barbieri
Niccolò (or Nicolò) Barbieri (Vercelli, 1586 - 1641) was an Italian writer and actor of the commedia dell'arte theatrical genre.

 He was also known as Beltrame di Milano ("Beltrame of Milan") in reference to one of his most popular characters, Beltrame; this was the main character of one
of Barbieri's best known plays, "L'inavertito", which is known to have inspired Moliere's "L'Étourdi ou Les Contretemps" ("The Blunderer").

 Besides popularizing Beltrame, Barbieri is also credited with creating another "commedia dell'arte" mask, Scapino.
</item 20>
=== END ITEM id=9da8d6c2a7169030 ===
