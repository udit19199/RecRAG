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

=== ITEM id=66349d66522e3aeb ===
Gold sentences and facts:
Sentence 0: With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment of the Jos Plateau .
  Fact 0.0: The Intertropical Convergence Zone (ITCZ) swings northward over West Africa from the Southern Hemisphere in April.
  Fact 0.1: In April, heavy showers come from pre-monsoonal convective clouds, mainly in the form of squall lines.
  Fact 0.2: The squall lines are also known as the north easterlies.
  Fact 0.3: The north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria.
  Fact 0.4: The two dominant airmasses in Nigeria are the Maritime tropical (south westerlies) and the Continental tropical (north easterlies).
  Fact 0.5: The pre-monsoonal showers begin in central Nigeria.
  Fact 0.6: The monsoons from the South Atlantic Ocean arrive in central Nigeria in July.
  Fact 0.7: The monsoons bring high humidity, heavy cloud cover and heavy rainfall to central Nigeria in July.
  Fact 0.8: The rainfall from the monsoons can be a daily occurrence in central Nigeria.
  Fact 0.9: The monsoon rainfall in central Nigeria lasts until September.
  Fact 0.10: The monsoons gradually begin retreating southward to the southern part of Nigeria when September arrives.
  Fact 0.11: Rainfall totals in central Nigeria vary from 1,100 mm (43.3 in) in the lowlands of the river Niger Benue trough.
  Fact 0.12: Rainfall totals in central Nigeria reach over 2,000 mm (78.7 in) along the south western escarpment of the Jos Plateau.

Retrieved items:
<item 1>
Geography of Nigeria
Annual rainfall totals vary from 2400 to over 4000 millimeters . Niger Delta cities and their annually rainfall totals in millimeters : Warri -- 2,730 mm
Forcados ( coastal town in the Niger Delta ) -- 4,870 mm Port Harcourt -- 2,400 mm Calabar ( coastal city ) -- 3,070 mm ( rainiest city with over one million
people in Nigeria ) Bonny ( south of Port Harcourt ) -- 4,200 mm Vegetation ( edit ) Vegetation map of Nigeria . Nigeria is covered by three types of vegetation
: forests ( where there is significant tree cover ) , savannahs ( insignificant tree cover , with grasses and flowers located between trees ) , and montane land
. ( The latter is the least common , and is mainly found in the mountains near the Cameroon border . ) Both the forest zone and the savannah zone are divided
into three parts . Some of the forest zone 's most southerly portion , especially around the Niger River and Cross River deltas , is mangrove swamp ( see
Central African mangroves ) .
</item 1>

<item 2>
Geography of Nigeria
In the rainy season it is damp , and the rainfalls are usually abundant . The dry season of Nigeria is a period of little cloud cover in the southern part of
Nigeria to virtually no cloud cover in the northern part of Nigeria . The sun shines through the atmosphere with little obstructions from the clear skies making
the dry season in Nigeria a period of warm weather conditions.In the middle of the dry season around December , a dusty wind from the Sahara Desert called the
harmattan enters Nigeria from the northeastern part of the country blocking sun rays partially from shining and also creating haze in the atmosphere , this
activities of the wind lowers temperatures considerably saving inhabitants for sometime , from the scorching heat that would have occurred as a result of
clearer skies during the dry season . But with the withdrawal of this wind around March to April following the onset of the rainy season , temperatures can go
as high as 44 ° C ( 111.2 ° F ) in some parts of Nigeria . Semi temperate weather conditions prevail on the highlands in central Nigeria above 1,200 metres (
3,937 ft ) above sea level , namely the Jos Plateau .
</item 2>

<item 3>
Geography of Nigeria
Geography of Nigeria - wikipedia Geography of Nigeria Jump to : navigation , search Location of Nigeria Nigeria map of Köppen climate classification . Satellite
image of Nigeria Nigeria is a country in West Africa . Nigeria shares land borders with the Republic of Benin in the west , Chad and Cameroon in the east , and
Niger in the north . Its coast lies on the Gulf of Guinea in the south and it borders Lake Chad to the northeast . Noted geographical features in Nigeria
include the Adamawa highlands , Mambilla Plateau , Jos Plateau , Obudu Plateau , the Niger River , River Benue and Niger Delta . Nigeria is found in the Tropics
, where the climate is seasonally damp and very humid . Nigeria is affected by four climate types ; these climate types are distinguishable , as one moves from
the southern part of Nigeria to the northern part of Nigeria through Nigeria 's middle belt . Contents ( hide ) 1 Climate types found in Nigeria 2 Seasons 3
Trade winds 3.1 Tropical maritime airmass 3.2 Tropical continental airmass 3.2.
</item 3>

<item 4>
Geography of Nigeria
The Tropical monsoon climate has a very small temperature range . Then temperature ranges are almost constant throughout the year , for example , Warri town in
the southern part of Nigeria , records a maximum of 28 ° C ( 82.4 ° F ) for its hottest month while its lowest temperature is 26 ° C ( 78.8 ° F ) in its coldest
month . The temperature difference of Warri town is not more than 2 ° C ( 5 ° F ) . The southern part of Nigeria experiences heavy and abundant rainfall . These
storms are usually convectional in nature due to the regions proximity , to the equatorial belt . The annual rainfall received in this region is very high ,
usually above the 2,000 mm ( 78.7 in ) rainfall totals giving for tropical rainforest climates worldwide . Over 4,000 mm ( 157.5 in ) of rainfall is received in
the coastal region of Nigeria around the Niger delta area . Bonny town found in the coastal region of the Niger delta area in southern Nigeria receives well
over 4,000 mm ( 157.5 in ) of rainfall annually .
</item 4>

<item 5>
Geography of Nigeria
The rest of the southeast receives between 2,000 and 3,000 mm ( 118.1 in ) of rain per year . The southern region of Nigeria experiences a double rainfall
maxima characterised by two high rainfall peaks , with a short dry season and a longer dry season falling between and after each peaks . The first rainy season
begins around March and last to the end of July with a peak in June , this rainy season is followed by a short dry break in August known as the August break
which is a short dry season lasting for two to three weeks in August . This break is broken by the short rainy season starting around early September and
lasting to Mid October with a peak period at the end of September . The ending of the short rainy season in October is followed by long dry season . This period
starts from late October and lasts till early March with peak dry conditions between early December and late February . The tropical savanna climate or tropical
wet and dry climate , is extensive in area and covers most of Western Nigeria to central Nigeria beginning from the Tropical rainforest climate boundary in
southern Nigeria to the central part of Nigeria , where it exerts enormous influence on the region .
</item 5>

<item 6>
Geography of Nigeria
These are the dry season and the rainy season . The dry season is accompanied by a dust laden airmass from the Sahara Desert , locally known as Harmattan , or
by its main name , The Tropical Continental ( CT ) airmass , while the rainy season is heavily influenced by an airmass originating from the south atlantic
ocean , locally known as the south west wind , or by its main name , The Tropical Maritime ( MT ) airmass . These two major wind systems in Nigeria are known as
the trade winds . Trade winds ( edit ) Tropical Maritime airmass ( edit ) The tropical maritime airmass ( MT ) is responsible for Nigeria 's rainy season . This
wind ( the tropical maritime airmass ) invades the country from February in the southern part of Nigeria while it takes longer for the wind to fully cover the
whole of the country , reaching the northern part of Nigeria in June . Its invasion is as a result of the northward retreat , of the tropical continental
airmass ( CT ) known as the harmattan .
</item 6>

<item 7>
Geography of Nigeria
Temperatures in the northern part of Nigeria can go as high as 48 ° C ( 118.4 ° F ) in cities like Maiduguri . The high temperatures coupled with an increase in
insolation causes a region of low pressure to develop over west Africa and Nigeria ( between March to May ) . The Tropical continental airmass ( CT ) from the
Sahara Desert in the northern part of West Africa , is weakened due to the overheating of the land surface in west Africa and Nigeria at this time . The
Tropical continental airmass ( CT ) begins to retreat northwards to the Sahara Desert due to massive heating of the land which transfers heat in the form of
convection into the Tropical continental airmass ( CT ) which constitutes the main layer of air above the land . This transfer of heat in the Tropical
continental airmass ( CT ) in turn , causes the wind to expand and become lighter as this is the normal behaviour for winds moving above intensely heated
grounds .
</item 7>

<item 8>
Geography of Nigeria
1 Effects of the tropical continental airmass 4 Temperature 5 Topography 6 Niger Delta 6.1 Vegetation of the Niger Delta 6.2 Human population in the Niger Delta
6.3 Rainfall in Niger Delta 7 Vegetation 8 Natural resources and land use 9 Extreme points 10 References Climate types found in Nigeria ( edit ) The tropical
monsoon climate , designated by the Köppen climate classification as `` Am '' , is found in the southern part of the country . This climate is influenced by the
monsoons originating from the South Atlantic ocean , which is brought into the country by the ( maritime tropical ) MT airmass , a warm moist sea to land
seasonal wind . Its warmth and high humidity gives it a strong tendency to ascend and produce copious rainfall , which is a result of the condensation of water
vapour in the rapidly rising air . The Tropical monsoon climate has a very small temperature range .
</item 8>

<item 9>
Geography of Nigeria
Southernmost point -- unnamed headland south of the town of Egeregere , Bayelsa State . Westernmost point -- unnamed location on the border with Benin Republic
immediately east of the Beninoise town of Jabata , Oyo State . References ( edit ) Jump up ^ http://www.britannica.com/EBchecked/topic/390302/monsoon Jump up ^
`` Archived copy '' . Archived from the original on 2011 - 05 - 11 . Retrieved 2011 - 05 - 27 . Jump up ^ http://iahs.info/redbooks/a281/iahs_281_277.pdf Jump
up ^ Adedoyin J.A. ( 1989 ) . `` Initiation of West African squall lines '' . Meteorology and Atmospheric Physics. 41 : 99 -- 103 . doi : 10.1007 / BF01043455 .
Jump up ^ `` Jos Plateau forest - grassland mosaic '' . Terrestrial Ecoregions . World Wildlife Fund .
</item 9>

<item 10>
Geography of Nigeria
Terrestrial Ecoregions . World Wildlife Fund . Jump up ^
http://sunday.dailytrust.com/index.php?option=com_content&view=article&id=3565:maiduguri-residents-how-we-cope-under-harsh-48-degree-celsius&catid=41:latest-news&Itemid=26
Archived 2011 - 08 - 30 at the Wayback Machine . Jump up ^ http://desertification.wordpress.com/2010/03/25/late-dust-storm-covers-nigeria-google-ap/ Jump up ^
College Park MD ( SPX ) ( Jun 11 , 2004 ) . `` EARTH OBSERVATION Researchers Seeing Double On African Monsoons '' . SPACE MEDIA NETWORK PROMOTIONS . Retrieved
27 May 2011 . Jump up ^ `` About the Country Nigeria '' . CANUK. 2011 . Archived from the original on 16 March 2011 . Retrieved 27 May 2011 . Jump up ^
http://www.nigeria-weather.com/ ^ Jump up to : `` Nigeria '' . Encarta . Microsoft .
</item 10>

<item 11>
Geography of Nigeria
Annual rainfall totals are lower compared to the southern and central part of Nigeria . The rainy season in the northern part of Nigeria last for only three to
four months ( June -- September ) . The rest of the year is hot and dry with temperatures climbing as high as 40 ° C ( 104.0 ° F ) . Alpine climate or highland
climate or mountain climate are found on highlands regions in Nigeria . Highlands with the alpine climate in Nigeria , are well over 1,520 metres ( 4,987 ft )
above sea level . Due to their location in the tropics , this elevation is high enough to reach the temperate climate line in the tropics thereby giving the
highlands , mountains and the plateau regions standing above this height , a cool mountain climate . Seasons ( edit ) Nigeria , like the rest of West Africa and
other tropical lands , has only two seasons . These are the dry season and the rainy season .
</item 11>

<item 12>
Geography of Nigeria
The Tropical continental airmass ( CT ) loses its strength as a major airmass in the region of west Africa and over Nigeria at this time ( around February in
the southern part of Nigeria to June in northern Nigeria ) and begins to retreat coupled with the rising of air in form of convection within this airmass (
Tropical continental airmass ( CT ) ) , further weakening the dominance of the wind over west Africa and Nigeria . The Tropical continental airmass ( CT )
finally retreats from most part of Nigeria , and the West African atmosphere around April to May , leaving an empty atmosphere over Nigeria . The sun 's rays
enters into the atmosphere of Nigeria more intense than it does during the presence of the Tropical continental airmass , which contained dust ( in form of haze
) that reduced the intensity of the sun . The overheating of the west Africa land mass and Nigeria in particular creates a low pressure region over west Africa
and Nigeria . This low pressure zone attracts the Tropical Maritime Airmass ( MT ) from the south Atlantic Ocean since areas of low pressures experiences inward
blowing winds because winds are moving air blowing outwards from regions of high pressure to regions of low pressure .
</item 12>

<item 13>
Geography of Nigeria
North of this is fresh water swamp , containing different vegetation from the salt water mangrove swamps , and north of that is rain forest . The savannah zone
's three categories are divided into mm ' Guinean forest - savanna mosaic , made up of plains of tall grass which are interrupted by trees , the most common
across the country ; Sudan savannah , similar but with shorter grasses and shorter trees ; and Sahel savannah patches of grass and sand , found in the northeast
. Natural resources and land Use ( edit ) Nigeria 's natural resources include but are not limited to petroleum ( see petroleum in Nigeria ) , tin , columbite ,
iron ore , coal , limestone , lead , zinc , natural gas , hydropower , and arable land . Extreme points ( edit ) This is a list of the extreme points of Nigeria
, the points that are farther north , south , east or west than any other location . Northernmost point -- unnamed location on the border with Niger immediately
northwest of the town of Chadawa , Sokoto State . Easternmost point -- unnamed location on the border with Cameroon immediately east of the village of Munyego ,
Borno State .
</item 13>

<item 14>
Geography of Nigeria
The Tropical Maritime Airmass is a warm humid and unstable trade wind due to its warmth . Convectional currents are easily set up within the airmass whenever
there is little instability in the airmass as a result of a slight to a very high orographic uplift in mountainous regions like the obudu plateau or the heating
of the land which can trigger the formation of cumulonimbus cloud leading to thunderstorms within the airmass . During the dominance of the Tropical Maritime
Airmass ( MT ) in the rainy season of Nigeria , mornings are bright and sunny , the sun 's heating of the land in the mornings and afternoons sets up
convectional currents , these currents rise vertically and cumulonimbus clouds are formed , by afternoons to evenings , torrential downpour follows . The
Easterly wave or the African easterly waves is another major contributor of rainfall during the summer monsoons months of May to September in Nigeria . The
nature of this waves changes at about the 15 degrees line . The waves that pass south of this line carry moisture and create convection that leads to rain
clouds .
</item 14>

<item 15>
Geography of Nigeria
This climate , the tropical savanna climate exhibits a well marked rainy season and a dry season with a single peak known as the summer maximum due to its
distance from the equator . Temperatures are above 18 ° C ( 64 ° F ) throughout the year . Abuja , Nigeria 's capital city found in central Nigeria , has a
temperature range of 18.45 ° C ( 65.21 ° F ) to 36.9 ° C ( 98.4 ° F ) , and an annual rainfall of about 1,500 mm ( 59.1 in ) with a single rainfall maxima in
September . The single Dry season experienced in this climate , the tropical savanna climate in central Nigeria beginning from December to march , is hot and
dry with the Harmattan wind , a continental tropical ( CT ) airmass laden with dust from the Sahara Desert prevailing throughout this period .
</item 15>

<item 16>
Geography of Nigeria
The airmass makes life difficult as a result of low visibility which hampers transportation . The dust haze creates an almost desert conditions in the country
during the dominance of the Tropical continental airmass ( the harmattan ) . But its coming brings some relief to farmers since the low humidity present in the
air quickens the drying of their crops . Temperature ( edit ) Nigeria 's location in the tropics has given her a tropical hot climate . Temperatures in Nigeria
vary according to the seasons of the year as with other lands found in the tropics . Nigeria 's seasons are determined by rainfall with rainy season and dry
season being the major seasons in Nigeria . The rainy season of Nigeria brings in cooler weather to the country as a result of an increased cloud cover that
acts as a blockage to the intense sunshine of the tropics by blocking much of the suns rays in the rainy season ; this in turn cools the land , and the winds
above the ground remains cool thereby making for cooler temperatures during the rainy season . But afternoons in the rainy season can be hot and humid , a
feature of tropical climates .
</item 16>

<item 17>
Geography of Nigeria
Nigeria 's northern end is south of the 15 degrees line at about 14 degrees . Nigeria 's location in the wetter part of the easterly waves south of the 15
degree line creates wetter climatic conditions for Nigeria especially during the monsoons . Tropical continental airmass ( edit ) The Tropical Continental
Airmass ( CT ) locally known as the harmattan , is a wind originating from North Africa which crosses the Sahara Desert into west Africa to Nigeria . This
airmass dominates Nigeria 's climate during the dry season from December to March . The Tropical continental airmass is dusty and creates a haze within the
atmosphere of west Africa and Nigeria when it predominates . The haze is as a result of the dust within the airmass limiting visibility and blocking much of the
sun 's rays from reaching the earth . Effects of the tropical continental airmass ( edit ) The mass has no ability of forming rain due to low humidity within
the airmass , since it crosses the Sahara Desert , it picks up dust instead of water thereby creating little chances for rainfall .
</item 17>

<item 18>
Geography of Nigeria
Temperatures on the Jos plateau ranges between 21 ° C to 25 ° C which are cool all year round . Temperate weather conditions occur on the highlands along the
Nigeria Cameroon border , in the eastern part of Nigeria . Highlands in these region attain an average height of more than 1,524 m ( 5,000 ft ) to some standing
above 2,000 metres ( 6,562 ft ) above sea level . The climate on these highlands is temperate all year round . The major highlands in this region are the Obudu
Plateau above 1,584 m ( 5,197 ft ) , Mambilla Plateau above 1,524 m ( 5,000 ft ) and Mt Chappal Waddi above 2,000 m ( 6,562 ft ) . Topography ( edit )
Topography of Nigeria Nigeria 's most expansive topographical region is that of the valleys of the Niger and Benue River valleys ( which merge into each other
and form a `` y '' shaped confluence at Lokoja ) . Plains rise to the north of the valleys .
</item 18>

<item 19>
Geography of Nigeria
The northward retreat of the tropical continental airmass ( CT ) , is caused by the sun 's northward shift from the tropic of capricorn in the southern
hemisphere to the tropic of cancer in the northern hemisphere . This shift begins from February and ends in June , when the sun is fully overhead , at the
tropic of cancer in the northern hemisphere . During this northward migration of the sun as a result of the earth tilting along its axis , the sun crosses the
equator ( around March ) , moving over west Africa at this time on its journey to the northern hemisphere . West Africa comes directly under the sun at this
time . The sun is overhead throughout west Africa and over Nigeria during this period of the sun 's northward migration to the tropic of cancer in the northern
hemisphere . The whole of West Africa is heated intensely as result of the increased insolation received from the sun being overhead over west Africa .
Temperatures can climb as high as 35 ° C ( 95.0 ° F ) over west Africa during this time .
</item 19>

<item 20>
Geography of Nigeria
With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from
pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two
dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria
while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which
can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in
central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment
of the Jos Plateau . The Sahel climate or tropical dry climate , is the predominant climate type in the northern part of Nigeria . Annual rainfall totals are
lower compared to the southern and central part of Nigeria .
</item 20>
=== END ITEM id=66349d66522e3aeb ===

=== ITEM id=5b6159b6ed864562 ===
Gold sentences and facts:
Sentence 0: Natural Born Killers Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119 minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million
  Fact 0.0: Natural Born Killers has a theatrical release poster.
  Fact 0.1: Natural Born Killers was directed by Oliver Stone.
  Fact 0.2: Natural Born Killers was produced by Jane Hamsher.
  Fact 0.3: Natural Born Killers was produced by Don Murphy.
  Fact 0.4: Natural Born Killers was produced by Clayton Townsend.
  Fact 0.5: Natural Born Killers has a screenplay by Richard Rutowski.
  Fact 0.6: Natural Born Killers has a screenplay by Oliver Stone.
  Fact 0.7: Natural Born Killers has a screenplay by David Veloz.
  Fact 0.8: Natural Born Killers has a story by Quentin Tarantino.
  Fact 0.9: Natural Born Killers stars Woody Harrelson.
  Fact 0.10: Natural Born Killers stars Juliette Lewis.
  Fact 0.11: Natural Born Killers stars Robert Downey, Jr.
  Fact 0.12: Natural Born Killers stars Tommy Lee Jones.
  Fact 0.13: Natural Born Killers stars Tom Sizemore.
  Fact 0.14: Natural Born Killers has cinematography by Robert Richardson.
  Fact 0.15: Natural Born Killers was edited by Hank Corwin.
  Fact 0.16: Natural Born Killers was edited by Brian Berdan.
  Fact 0.17: Natural Born Killers was produced by Regency Enterprises.
  Fact 0.18: Natural Born Killers was distributed by Warner Bros.
  Fact 0.19: Natural Born Killers has a release date of August 26, 1994.
  Fact 0.20: Natural Born Killers has a running time of 119 minutes.
  Fact 0.21: Natural Born Killers is from the United States.
  Fact 0.22: Natural Born Killers has English, Japanese and Navajo languages.
  Fact 0.23: Natural Born Killers had a budget of $34 million.
  Fact 0.24: Natural Born Killers had a box office of $50.3 million.
Sentence 1: Natural Born Killers is a 1994 American satirical black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass murderers , and are irresponsibly glorified by the mass media .
  Fact 1.0: Natural Born Killers is a 1994 American satirical black comedy crime film.
  Fact 1.1: Natural Born Killers was directed by Oliver Stone.
  Fact 1.2: Natural Born Killers stars Woody Harrelson.
  Fact 1.3: Natural Born Killers stars Juliette Lewis.
  Fact 1.4: Natural Born Killers stars Robert Downey Jr.
  Fact 1.5: Natural Born Killers stars Tom Sizemore.
  Fact 1.6: Natural Born Killers stars Tommy Lee Jones.
  Fact 1.7: Natural Born Killers was released in the United States on August 26, 1994.
  Fact 1.8: The film tells the story of two victims of traumatic childhoods.
  Fact 1.9: The two victims became lovers.
  Fact 1.10: The two victims became mass murderers.
  Fact 1.11: The two victims are irresponsibly glorified by the mass media.

Retrieved items:
<item 1>
Natural Born Killers
Emil Reingold Pruitt Taylor Vince as Deputy Warden Kavanaugh Joe Grifasi as Deputy Sheriff Duncan Homolka Everett Quinton as Deputy Wurlitzer Marshall Bell as
Deputy Peter Crombie as Intense cop Grand L. Bush as Prison inmate Louis Lombardi as Deputy `` Sparky '' Dale Dye as Dale Wrigley Corey Everson as Mallory Knox
in TV reconstruction O - Lan Jones as Mabel James Gammon ( uncredited ) as Redneck buddy Mark Harmon ( uncredited ) as Mickey Knox in TV reconstruction Adrien
Brody and David Pasquesi ( uncredited ) as Gale 's cameramen Arliss Howard ( uncredited ) as Owen Traft , Mickey and Mallory 's Guardian angel / The Demon
Deleted scenes Ashley Judd as Grace Mulberry Rachel Ticotin as Prosecutor Wanda Bisbing Peter and David Paul as Simon and Norman Hun Denis Leary and Bret Hart
as Prison inmates Production Natural Born Killers was based upon a screenplay written by Quentin Tarantino , in which a married couple suddenly decide to go on
a killing spree .
</item 1>

<item 2>
Natural Born Killers
( 2017 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Natural_Born_Killers&oldid=819366442 '' Categories : 1994 films 1990s crime films 1990s
drama films American films American black comedy films American crime drama films American independent films American satirical films English - language films
Film duos Films about psychopaths Films directed by Oliver Stone Films set in the 1990s Films set in Arizona Films set in Illinois Films set in Indiana Films
set in New Mexico Films shot in multiple formats Films with live action and animation Incest in film Matricide in fiction Obscenity controversies in film
Patricide in fiction Regency Enterprises films Road movies Screenplays by Oliver Stone Screenplays by Quentin Tarantino Serial killer films Venice Grand Special
Jury Prize winners Warner Bros.
</item 2>

<item 3>
Natural Born Killers
Style Natural Born Killers is shot and edited in a frenzied and psychedelic style consisting of black and white , animation , and other unusual color schemes ,
and employing a wide range of camera angles , filters , film stocks , lenses , and special effects . Much of the film is told via parodies of television shows ,
including a scene ( I Love Mallory ) presented in the style of a sitcom about a dysfunctional family . Commercials which were commonly on the air at the time of
the film 's release make brief , intermittent appearances . In his DVD director 's commentary , Stone goes into great detail about the look of the film ,
explaining scene by scene why a particular look was chosen for a particular scene . According to Hollywood.com , Natural Born Killers is a satirical crime film
, while Foster Hirsch deemed it `` the crime film as would - be social and cultural satire '' . Stone considered it his road film , specifically naming Bonnie
and Clyde as a source of inspiration .
</item 3>

<item 4>
Natural Born Killers
The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass
murderers , and are irresponsibly glorified by the mass media . The film is based on an original screenplay by Quentin Tarantino that was heavily revised by
writer David Veloz , associate producer Richard Rutowski , and director Stone ; Tarantino received story credit . Jane Hamsher , Don Murphy , and Clayton
Townsend produced the film , with Arnon Milchan , Thom Mount , and Stone as executive producers . The film was released theatrically on August 26 , 1994 in the
United States , February 24 , 1995 and premiered on Venice Film Festival on August 29 , 1994 . The film was a box office success , grossing over $50 million
against a production budget of $34 million , and received generally mixed to positive reviews from critics , who praised the cast 's performances , the movie 's
humor , plot , and combination of action and romance , but found the film much too violent and graphic .
</item 4>

<item 5>
Natural Born Killers
Nytimes.com ( 1996 - 04 - 14 ) . Retrieved on 2014 - 05 - 22 . Jump up ^ Natural Born Killers ( Unrated Director 's Cut ) ( Blu - ray ) : Woody Harrelson ,
Juliette Lewis , Tom Sizemore , Oliver Stone : Movies & TV . Amazon.com . Retrieved on 2014 - 05 - 22 . Jump up ^ `` ' Natural Born Killers ' Is Banned in
Ireland '' . NY Times . Retrieved 2013 - 05 - 26 . Jump up ^ `` Irish Film Institute - Natural Born Killers '' . Irish Film Institute . Retrieved 2013 - 05 - 26
. Jump up ^ ( 1 ) Archived March 19 , 2015 , at the Wayback Machine . Jump up ^ `` Natural Born Killers given video release '' . The Guardian . London . May 16
, 2001 .
</item 5>

<item 6>
Natural Born Killers
Natural Born Killers - Wikipedia Natural Born Killers Jump to : navigation , search Not to be confused with Natural Born Killaz . Natural Born Killers
Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz
Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by
Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119
minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million Natural Born Killers is a 1994 American satirical
black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The
film was released in the United States on August 26 , 1994 .
</item 6>

<item 7>
Natural Born Killers
McClusky and his guards are then quickly massacred by hordes of inmates . Mickey and Mallory steal a van and kill the last guard ; Owen 's fate is unknown .
Escaping to a rural location , they give a final interview to Gale , whose ear they have seemingly removed ( implied , but as a camera track reveals ) , before
they tell him he must die also . He attempts various arguments to change their minds , finally appealing to their trademark practice of leaving one survivor ;
Mickey informs him they are leaving a witness to tell the tale , his camera . Gale accepts his fate and extends his arms as if on a cross as they shoot him dead
while his unattended camera continues to roll . The couple is shown several years later , in an RV , with Mickey driving and a pregnant Mallory watching their
two children play . Cast Main article : List of Natural Born Killers characters Woody Harrelson as Mickey Knox Juliette Lewis as Mallory Wilson Knox Robert
Downey , Jr. as Wayne Gale Tom Sizemore as Detective Jack Scagnetti Tommy Lee Jones as Warden Dwight McClusky Rodney Dangerfield as Ed Wilson Edie McClurg as
Mrs.
</item 7>

<item 8>
Natural Born Killers
Dre `` Born Bad '' -- Juliette Lewis `` Fall of the Rebel Angels '' ( Edit ) -- Sergio Cervetti `` Forkboy '' -- Lard `` Batonga in Batongaville '' ( Edit ) --
`` A Warm Place '' ( Edit ) -- Nine Inch Nails `` Allah , Mohammad , Char , Yaar '' -- Nusrat Fateh Ali Khan `` The Future '' ( Edit ) -- Leonard Cohen `` What
Would U Do ? '' -- Tha Dogg Pound Tracks 10 , 13 , 18 , 20 , 23 , and 25 are assembled from various recordings and dialogue from the film . See also Film in the
United States portal 1990s portal Charles Starkweather References Jump up ^ `` NATURAL BORN KILLERS ( 18 ) '' . British Board of Film Classification . December
20 , 1994 . Retrieved September 25 , 2014 . ^ Jump up to : `` Natural Born Killers ( 1994 ) '' . Box Office Mojo. 1994 - 10 - 18 . Retrieved 2016 - 01 - 06 .
</item 8>

<item 9>
Natural Born Killers
The Guardian . London . May 16 , 2001 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly ( archived at Internet Archive ) , 2010 - 01 - 06 ,
Archived from the original on January 6 , 2010 , retrieved 2016 - 06 - 10 CS1 maint : Unfit url ( link ) Further reading Hamsher , Jane ( 1998 ) . Killer
Instinct . Broadway . Hanley , Jason . ( 2001 ) `` Natural Born Killers : Music and Image in Postmodern Film , '' in Postmodern Music / Postmodern Thought ,
Routledge . ed . Joseph Auner and Judy Lochhead , pp. 335 -- 359 . External links Wikiquote has quotations related to : Natural Born Killers Natural Born
Killers on IMDb Natural Born Killers at Box Office Mojo Natural Born Killers at Rotten Tomatoes Natural Born Killers at Metacritic `` Natural Born Killers :
Beyond Good and Evil '' , by Heidi Nelson Hochenedel , Ph. D .
</item 9>

<item 10>
Natural Born Killers
As Stone himself says , `` In its own way , Natural Born Killers is ultimately a very optimistic film about the future . It 's about freedom , and the ability
of every human being to get it . '' Release Box Office This section needs expansion . You can help by adding to it . ( November 2014 ) In its opening weekend ,
Natural Born Killers grossed a total of $11,166,687 in 1,510 theaters . As of January 12 , 2007 , the film had grossed a total of $50,282,766 domestically ,
compared to its $34 million budget . Critical response The film received a mixed critical response . As of December 1 , 2017 , the review aggregator Rotten
Tomatoes records an average response of 46 % , based on 37 reviews . However , Metacritic records a score of 74 out of 100 based on 20 reviews . Roger Ebert of
the Chicago Sun - Times gave the film four stars out of four and wrote , `` Seeing this movie once is not enough . The first time is for the visceral experience
, the second time is for the meaning . ''
</item 10>
=== END ITEM id=5b6159b6ed864562 ===

=== ITEM id=848cdca5ee662bc8 ===
Gold sentences and facts:
Sentence 0:  He is most well known for providing the singing voice of Tony (played onscreen by Richard Beymer) in the 1961 film musical "West Side Story".
  Fact 0.0: This person is most well known for providing the singing voice of Tony in the 1961 film musical "West Side Story".
  Fact 0.1: Richard Beymer played Tony onscreen in the 1961 film musical "West Side Story".
Sentence 1:  The film was nominated for 11 Academy Awards and won 10, including Best Picture (as well as a special award for Robbins), becoming the record holder for the most wins for a movie musical.
  Fact 1.0: West Side Story was nominated for 11 Academy Awards.
  Fact 1.1: West Side Story won 10 Academy Awards.
  Fact 1.2: West Side Story won Best Picture.
  Fact 1.3: West Side Story won a special award for Robbins.
  Fact 1.4: West Side Story became the record holder for the most wins for a movie musical.

Retrieved items:
<item 1>
Triple Crown of Acting
The Triple Crown of Acting is a term used in the American entertainment industry to describe actors who have won a competitive Academy Award, Emmy Award, and
Tony Award in the acting categories.

 23 people have achieved the triple crown of acting (14 women, 9 men).

 Helen Hayes' Emmy Award win on February 5, 1953, made her the first person to achieve the triple crown.

 Thomas Mitchell became the first man to achieve the triple crown with his Tony Award win later the same year on March 29, 1953.

 Hayes and Rita Moreno are the only triple crown winners in competitive acting categories who have also won a Grammy Award to complete the EGOT.
</item 1>

<item 2>
Jimmy Bryant (singer)
James Howard Bryant (born June 2, 1929) is a singer, arranger and composer.

 He is most well known for providing the singing voice of Tony (played onscreen by Richard Beymer) in the 1961 film musical "West Side Story".

 While he received no screen credit, he states that Beymer was "a nice guy, and every time he did an interview he would mention my name."

 He also sang for James Fox in the 1967 film musical "Thoroughly Modern Millie", and sang in "The Telephone Hour" number in "Bye Bye Birdie".

 He also sang in the group that performed the theme song of the TV series "Batman".
</item 2>

<item 3>
The Skydivers
The Skydivers is a 1963 film produced by Anthony Cardoza and written and directed by Coleman Francis, who together also made The Beast of Yucca Flats.

 It stars actress Kevin Casey as Beth, along with, also from "The Beast of Yucca Flats", Eric Tomlin as Joe, Anthony Cardoza as Harry, and Marcia Knight as
Suzy.

 The film contains performances by influential Nashville guitarist Jimmy Bryant.
</item 3>

<item 4>
Academy Honorary Award
The Academy Honorary Award – instituted in 1948 for the 21st Academy Awards (previously called the Special Award, which was first presented in early 1929) – is
given annually by the Board of Governors of the Academy of Motion Picture Arts and Sciences (AMPAS) to celebrate motion picture achievements that are not
covered by existing Academy Awards, although prior winners of competitive Academy Awards are not excluded from receiving the Honorary Award.

 Unless otherwise specified, Honorary Award recipients receive the same gold Oscar statuettes received by winners of the competitive Academy Awards.

 Unlike the Special Achievement Award instituted in 1972 (and discontinued in 1995), those on whom the Academy confers its Honorary Award do not have to meet
"the Academy's eligibility year and deadline requirements."

 Like the Special Achievement Award, the Special Award and Honorary Award have been used to reward significant achievements of the year that did not fit in
existing categories, subsequently leading the Academy to establish several new categories, and to honor exceptional career achievements, contributions to the
motion picture industry, and service to the Academy.
</item 4>

<item 5>
Somebody Up There Likes Me (1956 film)
Somebody Up There Likes Me is a 1956 American drama film based on the life of middleweight boxing legend Rocky Graziano.

 Joseph Ruttenberg was awarded a 1956 Oscar in the category of Best Cinematography (Black and White).

 The film also won the Oscar for Best Art Direction (Cedric Gibbons, Malcolm F. Brown, Edwin B. Willis, F. Keogh Gleason).

 It was directed by Robert Wise.
</item 5>

<item 6>
Romeo and Juliet (1968 film soundtrack)
The soundtrack for the 1968 film "Romeo and Juliet" was composed and conducted by Nino Rota.

 It was originally released as a vinyl record, containing nine entries, most notably the song "What Is a Youth", composed by Nino Rota, written by Eugene Walter
and performed by Glen Weston.

 The music score won a Silver Ribbon award of the Italian National Syndicate of Film Journalists in 1968 and was nominated for two other awards (BAFTA Award for
Best Film Music in 1968 and Golden Globe Award for Best Original Score in 1969).
</item 6>

<item 7>
The Godfather (soundtrack)
The Godfather is the soundtrack from the film of the same name, released in 1972 by Paramount Records, and in 1991 on compact disc by MCA.

 Unless noted, the cues were composed by Nino Rota and conducted by Carlo Savina (who was credited on the LP, but not the CD).

 The song "I Have but One Heart" is sung by Al Martino, who performed it in the film as character Johnny Fontane.
</item 7>

<item 8>
Speedy West
Wesley Webb West (January 25, 1924 – November 15, 2003), better known as Speedy West, was an American pedal steel guitarist and record producer.

 He frequently played with Jimmy Bryant, both in their own duo and as part of the regular Capitol Records backing band for Tennessee Ernie Ford and many others.

 He also played on Loretta Lynn's first single.
</item 8>

<item 9>
Geoffrey Rush
Geoffrey Roy Rush {'1': ", '2': ", '3': ", '4': "} (born 6 July 1951) is an Australian actor and film producer.

 Rush is the youngest amongst the few people who have won the "Triple Crown of Acting": the Academy Award, the Primetime Emmy Award, and the Tony Award.

 He has won one Academy Award for acting (from four nominations), three British Academy Film Awards (from five nominations), two Golden Globe Awards and four
Screen Actors Guild Awards. Rush is the founding President of the Australian Academy of Cinema and Television Arts and was named the 2012 Australian of the
Year.

 He is also the first actor to win the Academy Award, BAFTA Award, Critics' Choice Movie Award, Golden Globe Award, and Screen Actors Guild Award for a single
performance in film for his performance in "Shine" (1996).
</item 9>

<item 10>
F. Keogh Gleason
Francis Keogh Gleason (April 14, 1906 – December 18, 1982) was a resident set decorator at MGM studios for over 40 years.

 In that time he won 4 Academy Awards (for "An American in Paris" in 1951, "The Bad and the Beautiful" in 1952, "Somebody Up There Likes Me" in 1956 and "Gigi"
in 1958) and was nominated an additional 3 times.

 Gleason graduated from the Minnesota School of Fine Arts (now known as the Minneapolis College of Art and Design) in 1927.
</item 10>

<item 11>
Tommy Atkins (director)
Tommy Atkins was an American director of the silent and early sound film eras.

 Born on July 18, 1887 in Springfield, Massachusetts, he would make his entrance into the film industry as the assistant director to Ralph Ince on the 1920
silent film, "Out of the Snows".

 It would be another eight years before he would make another film, again as assistant director, this time for FBO Pictures, on another silent film, "Crooks
Can't Win".

 He'd work as the assistant director on another sixteen films between 1928 and 1934, the most notable of which would be 1933's "Morning Glory", directed by
Lowell Sherman and starring Katharine Hepburn and Douglas Fairbanks Jr..

 In 1934 he would be given the chance to helm his first picture, "The Silver Streak", which was one of the top money-makers for RKO Pictures that year.

 He would only direct two more films, the second of which, "Hi, Gaucho!

", he would also write the story for.
</item 11>

<item 12>
West Side Story (film)
West Side Story is a 1961 American musical romantic drama film directed by Robert Wise and Jerome Robbins.

 The film is an adaptation of the 1957 Broadway musical of the same name, which in turn was inspired by William Shakespeare's play "Romeo and Juliet".

 It stars Natalie Wood, Richard Beymer, Russ Tamblyn, Rita Moreno, and George Chakiris, and was photographed by Daniel L. Fapp, A.S.C., in Super Panavision 70.

 Released on October 18, 1961 through United Artists, the film received high praise from critics and viewers, and became the second highest grossing film of the
year in the United States.

 The film was nominated for 11 Academy Awards and won 10, including Best Picture (as well as a special award for Robbins), becoming the record holder for the
most wins for a movie musical.
</item 12>

<item 13>
Around the World (1956 song)
"Around the World" was the theme tune from the 1956 movie "Around the World in 80 Days" In the film, only an instrumental version of the song appeared, although
the vocal version has become by far the better known one.

 The song was written by Harold Adamson and Victor Young; Young died in 1956, several weeks after the film's release and he received the Academy Award for Best
Music, Scoring of a Dramatic or Comedy Picture posthumously.

 Young's orchestral version was a #13 hit on the Billboard charts in 1957.

 The recording by Bing Crosby was the B-side of the Victor Young version in 1957, on Festival SP45-1274 in Australia, and was a joint charting success.
</item 13>

<item 14>
Sing (2016 American film)
Sing is a 2016 American 3D computer-animated musical comedy film produced by Illumination Entertainment.

 It was directed and written by Garth Jennings, co-directed by Christophe Lourdelet, and starring the voices of Matthew McConaughey, Reese Witherspoon, Seth
MacFarlane, Scarlett Johansson, John C. Reilly, Taron Egerton, and Tori Kelly.

 The film is about a group of anthropomorphic animals that enter a singing competition, hosted by a koala hoping to save his theater.
</item 14>

<item 15>
Pinocchio (1957 TV-musical)
Pinocchio, a 1957 television production of "Pinocchio", is a live (and live-action) musical version starring Mickey Rooney in the title role of the puppet who
wishes to become a real boy.

 Based on the novel by Carlo Collodi which also inspired the classic Walt Disney animated film, this version featured a now-forgotten new score by Alec Wilder
and William Engvick.

 It was telecast once on NBC as a television special, and, as far as is known, never rebroadcast by NBC, or even restaged with a different cast as was Rodgers
and Hammerstein's "Cinderella".

 Nor has it ever been issued on VHS or DVD.

 Other notable actors who appeared in the special included Walter Slezak (as Geppetto), Fran Allison (as the Blue Fairy), Martyn Green (as the Fox), Jerry
Colonna (as a Ringmaster), and Stubby Kaye as a Town Crier, a role he repeated in Wilder and Engvick's 1958 television musical, "Hansel and Gretel".

 "Pinocchio" was directed by noted Broadway choreographer Hanya Holm.
</item 15>

<item 16>
Academy Honorary Award
The Academy Honorary Award is often awarded in preference to those with noted achievements in motion pictures who have nevertheless never won an Academy Award.

 Thus, many of its recipients are Classic Hollywood stars, such as Lillian Gish, Barbara Stanwyck, Kirk Douglas, and Lauren Bacall.
</item 16>

<item 17>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 17>

<item 18>
James Garner filmography
The following is the filmography for American actor James Garner.

 Garner was known for prominent roles in films such as "Sayonara" (1957) with Marlon Brando, "Cash McCall" (1960) with Natalie Wood, "The Great Escape" (1963)
with Steve McQueen, "The Thrill of It All" (1963) with Doris Day, "Move Over, Darling" (1963) with Doris Day, "The Wheeler Dealers" (1963) with Lee Remick,
Paddy Chayevsky's "The Americanization of Emily" (1964) with Julie Andrews, "Hour of the Gun" (1967), "Marlowe" (1969) with Bruce Lee, "Support Your Local
Sheriff!

"
</item 18>

<item 19>
Jimmy Tatro
James Richard Tatro (born February 16, 1992) is an American actor, comedian, writer and YouTube personality.

 He is the creator and star of the YouTube channel "LifeAccordingToJimmy", which has about 2.7 million subscribers and over 440 million video views.

 Tatro writes, produces and directs each of his video sketches with his friend, Christian A. Pierce.

 Tatro has appeared in "Divergent", "Grown Ups 2", "22 Jump Street" and "", and will appear in the film "Camp Manna" alongside Gary Busey, set to be released in
2017.

 He is also starring in the true-crime satire, "American Vandal", in which he plays Dylan Maxwell, the accused vandal.

 He will also appear in the movie, Action No. 1, a film about a group of people who attempt to steal the first comic book with Superman off the actor Nicholas
Cage.
</item 19>

<item 20>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 20>
=== END ITEM id=848cdca5ee662bc8 ===

=== ITEM id=3758211f846e6042 ===
Gold sentences and facts:
Sentence 0: Angular cheilitis can be caused by infection , irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph . aureus . Irritants include poorly fitting dentures , licking the lips or drooling , mouth breathing resulting in a dry mouth , sun exposure , overclosure of the mouth , smoking , and minor trauma . Allergies may include substances like toothpaste , makeup , and food . Often a number of factors are involved . Other factors may include poor nutrition or poor immune function . Diagnosis may be helped by testing for infections and patch testing for allergies .
  Fact 0.0: Angular cheilitis can be caused by infection.
  Fact 0.1: Angular cheilitis can be caused by irritation.
  Fact 0.2: Angular cheilitis can be caused by allergies.
  Fact 0.3: Infections that cause angular cheilitis include infection by fungi such as Candida albicans.
  Fact 0.4: Infections that cause angular cheilitis include infection by bacteria such as Staph. aureus.
  Fact 0.5: Irritants that cause angular cheilitis include poorly fitting dentures.
  Fact 0.6: Irritants that cause angular cheilitis include licking the lips or drooling.
  Fact 0.7: Irritants that cause angular cheilitis include mouth breathing resulting in a dry mouth.
  Fact 0.8: Irritants that cause angular cheilitis include sun exposure.
  Fact 0.9: Irritants that cause angular cheilitis include overclosure of the mouth.
  Fact 0.10: Irritants that cause angular cheilitis include smoking.
  Fact 0.11: Irritants that cause angular cheilitis include minor trauma.
  Fact 0.12: Allergies that cause angular cheilitis may include substances like toothpaste.
  Fact 0.13: Allergies that cause angular cheilitis may include substances like makeup.
  Fact 0.14: Allergies that cause angular cheilitis may include substances like food.
  Fact 0.15: Often a number of factors are involved in angular cheilitis.
  Fact 0.16: Other factors may include poor nutrition.
  Fact 0.17: Other factors may include poor immune function.
  Fact 0.18: Diagnosis of angular cheilitis may be helped by testing for infections.
  Fact 0.19: Diagnosis of angular cheilitis may be helped by patch testing for allergies.

Retrieved items:
<item 1>
Angular cheilitis
Angular cheilitis - wikipedia Angular cheilitis Jump to : navigation , search Angular cheilitis Synonyms Rhagades , perlèche , cheilosis , angular cheilosis ,
commissural cheilitis , angular stomatitis Bilateral angular cheilitis in an elderly individual with false teeth , iron deficiency anemia and dry mouth
Pronunciation / kaɪˈlaɪtɪs / Specialty Dermatology Symptoms Redness , skin breakdown and crusting at the corner of the mouth Usual onset Children , 30s to 60s
Duration Days to years Causes Infection , irritation , allergies Treatment Based on cause , barrier cream Frequency 0.7 % of the population Angular cheilitis (
AC ) , is inflammation of one or both corners of the mouth . Often the corners are red with skin breakdown and crusting . It can also be itchy or painful . The
condition can last for days to years . Angular cheilitis is a type of cheilitis ( inflammation of the lips ) . Angular cheilitis can be caused by infection ,
irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph .
</item 1>

<item 2>
Angular cheilitis
In chronic angular cheilitis , there may be suppuration ( pus formation ) , exfoliation ( scaling ) and formation of granulation tissue . Sometimes contributing
factors can be readily seen , such as loss of lower face height from poorly made or worn dentures , which results in mandibular overclosure ( `` collapse of
jaws '' ) . If there is a nutritional deficiency underlying the condition , various other signs and symptoms such as glossitis ( swollen tongue ) may be present
. In people with angular cheilitis who wear dentures , often there may be erythematous mucosa underneath the denture ( normally the upper denture ) , an
appearance consistent with denture - related stomatitis . Typically the lesions give symptoms of soreness , pain , pruritus ( itching ) or burning or a raw
feeling . Causes ( edit ) Angular cheilitis is thought to be multifactorial disorder of infectious origin , with many local and systemic predisposing factors .
The sores in angular cheilitis are often infected with fungi ( yeasts ) , bacteria , or a combination thereof ; this may represent a secondary , opportunistic
infection by these pathogens .
</item 2>

<item 3>
Angular cheilitis
Infections include by fungi such as Candida albicans and bacteria such as Staph . aureus . Irritants include poorly fitting dentures , licking the lips or
drooling , mouth breathing resulting in a dry mouth , sun exposure , overclosure of the mouth , smoking , and minor trauma . Allergies may include substances
like toothpaste , makeup , and food . Often a number of factors are involved . Other factors may include poor nutrition or poor immune function . Diagnosis may
be helped by testing for infections and patch testing for allergies . Treatment for angular cheilitis is typically based on the underlying causes along with the
use of a barrier cream . Frequently an antifungal and antibacterial cream is also tried . Angular cheilitis is a fairly common problem , with estimates that it
affects 0.7 % of the population . It occurs most often in the 30s to 60s , although is also relatively common in children . In the developing world , iron and
vitamin deficiencies are a common cause .
</item 3>

<item 4>
Angular cheilitis
The corner of the mouth is normally exposed to saliva more than any other part of the lips . Reduced lower facial height ( vertical dimension or facial support
) is usually caused by edentulism ( tooth loss ) , or wearing worn down , old dentures or ones which are not designed optimally . This results in overclosure of
the mandible ( collapse of the jaws ) , which extenuates the angular skin folds at the corners of the mouth , in effect creating an intertriginous skin crease .
The tendency of saliva to pool in these areas is increased , constantly wetting the area , which may cause tissue maceration and favors the development of a
yeast infection . As such , angular cheilitis is more commonly seen in edentulous people ( people without any teeth ) . It is by contrast uncommon in persons
who retain their natural teeth . Angular cheilitis is also commonly seen in denture wearers . Angular cheilitis is present in about 30 % of people with denture
- related stomatitis .
</item 4>

<item 5>
Angular cheilitis
It is thought that reduced vertical dimension of the lower face may be a contributing factor in up to 11 % of elderly persons with angular cheilitis and in up
to 18 % of denture wearers who have angular cheilitis . Reduced vertical dimension can also be caused by tooth migration , wearing orthodontic appliances , and
elastic tissue damage caused by ultraviolet light exposure and smoking . Habits or conditions that keep the corners of the mouth moist might include chronic lip
licking , thumb sucking ( or sucking on other objects such as pens , pipes , lollipops ) , dental cleaning ( e.g. flossing ) , chewing gum , hypersalivation ,
drooling and mouth breathing . Some consider habitual lip licking or picking to be a form of nervous tic , and do not consider this to be true angular cheilitis
, instead calling it perlèche ( derived from the French word pourlècher meaning `` to lick one 's lips '' ) , or `` factitious cheilitis '' is applied to this
habit .
</item 5>

<item 6>
Angular cheilitis
The term `` cheilocandidiasis '' describes exfoliative ( flaking ) lesions of the lips and the skin around the lips , and is caused by a superficial candidal
infection due to chronic lip licking . Less severe cases occur during cold , dry weather , and is a form of chapped lips . Individuals may lick their lips in an
attempt to provide a temporary moment of relief , only serving to worsen the condition . The sunscreen in some types of lip balm degrades over time into an
irritant . Using expired lipbalm can initiate mild angular cheilitis , and when the person applies more lipbalm to alleviate the cracking , it only aggravates
it . Because of the delayed onset of contact dermatitis and the recovery period lasting days to weeks , people typically do not make the connection between the
causative agent and the symptoms . Nutritional deficiencies ( edit ) Several different nutritional deficiency states of vitamins or minerals have been linked to
AC . It is thought that in about 25 % of people with AC , iron deficiency or deficiency of B vitamins are involved . Nutritional deficiencies may be a more
common cause of AC in Third World countries .
</item 6>

<item 7>
Angular cheilitis
Examples include cocaine , methamphetamines , heroin , and hallucinogens . Allergic contact dermatitis ( edit ) See also : Allergic contact cheilitis , Allergic
contact dermatitis , and Allergic contact stomatitis Patch test Allergic reactions may account for about 25 -- 34 % of cases of generalized cheilitis ( i.e. ,
inflammation not confined to the angles of the mouth ) . It is unknown how frequently allergic reactions are responsible for cases of angular cheilitis , but
any substance capable of causing generalized allergic cheilitis may present involving the corners of the mouth alone . Examples of potential allergens include
substances that may be present in some types of lipstick , toothpaste , acne products , cosmetics , chewing gum , mouthwash , foods , dental appliances , and
materials from dentures or mercury containing amalgam fillings . It is usually impossible to tell the difference between irritant contact dermatitis and
allergic contact dermatitis without a patch test . Diagnosis ( edit ) Photographic Comparison of : 1 ) a Canker Sore - inside the mouth , 2 ) Herpes , 3 )
Angular Cheilitis and 4 ) Chapped Lips .
</item 7>

<item 8>
Angular cheilitis
A cold sore at the corner of the mouth behaves similarly to elsewhere on the lips , and follows a pattern of vesicle ( blister ) formation followed by rupture
leaving a crusted sore which resolves in about 7 -- 10 days , and recurs in the same spot periodically , especially during periods of stress . Rather than
utilizing antifungal creams , angular herpes simplex is treated in the same way as a cold sore , with topical antiviral drugs such as aciclovir . Irritation
contact dermatitis ( edit ) A famous sketch by Leonardo da Vinci in preparation to depict the face of Judas Iscariot in The Last supper . The subject shows
overclosure of the jaws and loss of facial support around the mouth . Pronounced skin folds extending from the corner of the mouth . Main article : Irritant
contact dermatitis 22 % of cases of angular cheilitis are due to irritants . Saliva contains digestive enzymes , which may have a degree of digestive action on
tissues if they are left in contact . The corner of the mouth is normally exposed to saliva more than any other part of the lips .
</item 8>

<item 9>
Angular cheilitis
Such examples include people with anorexia nervosa . Other disorders may cause lip enlargement ( e.g. orofacial granulomatosis ) , which alters the local
anatomy and extenuates the skin folds at the corners of the mouth . More still may be involved because they affect the immune system , allowing normally
harmless organisms like Candida to become pathogenic and cause an infection . Xerostomia ( dry mouth ) is thought to account for about 5 % of cases of AC .
Xerostomia itself has many possible causes , but commonly the cause may be side effects of medications , or conditions such as Sjögren 's syndrome . Conversely
, conditions which cause drooling or sialorrhoea ( excessive salivation ) can cause angular cheilitis by creating a constant wet environment in the corners of
the mouth . About 25 % of people with Down syndrome appear to have AC . This is due to relative macroglossia , an apparently large tongue in a small mouth ,
which may constantly stick out of the mouth causing maceration of the corners of the mouth with saliva .
</item 9>

<item 10>
Angular cheilitis
In some cases , the lesion may be confined to the mucosa of the lips , and in other cases the lesion may extend past the vermilion border ( the edge where the
lining on the lips becomes the skin on the face ) onto the facial skin . Initially , the corners of the mouth develop a gray - white thickening and adjacent
erythema ( redness ) . Later , the usual appearance is a roughly triangular area of erythema , edema ( swelling ) and breakdown of skin at either corner of the
mouth . The mucosa of the lip may become fissured ( cracked ) , crusted , ulcerated or atrophied . There is not usually any bleeding . Where the skin is
involved , there may be radiating rhagades ( linear fissures ) from the corner of the mouth . Infrequently , the dermatitis ( which may resemble eczema ) can
extend from the corner of the mouth to the skin of the cheek or chin . If Staphylococcus aureus is involved , the lesion may show golden yellow crusts .
</item 10>
=== END ITEM id=3758211f846e6042 ===
