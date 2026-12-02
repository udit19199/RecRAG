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

=== ITEM id=36c7216808c13661 ===
Gold sentences and facts:
Sentence 0: The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the headquarters of book publisher Random House and a luxury apartment complex.
  Fact 0.0: The Random House Tower is also known as the Park Imperial Apartments.
  Fact 0.1: The Random House Tower is a 52-story mixed-use tower.
  Fact 0.2: The Random House Tower is in New York City, United States.
  Fact 0.3: The Random House Tower is used as the headquarters of book publisher Random House.
  Fact 0.4: The Random House Tower is used as a luxury apartment complex.
Sentence 1:  It currently carries the Vornado Realty Trust corporate headquarters.
  Fact 1.0: The Random House Tower currently carries the Vornado Realty Trust corporate headquarters.

Retrieved items:
<item 1>
Robert B. Atwood Building
The Robert B. Atwood Building is an office building located at 550 West 7th Avenue in Downtown Anchorage, Alaska.

 The building houses government offices for the State of Alaska.

 Standing at 20 stories and 81 m (265 ft), it is the second-tallest building in Alaska.

 The building was formerly known as the "Bank of America Center".

 Together with the slightly taller Conoco-Phillips Building, the skyscraper defines Anchorage's skyline.
</item 1>

<item 2>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 2>

<item 3>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 3>

<item 4>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 4>

<item 5>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 5>

<item 6>
HSBC Building, the Bund
The HSBC Building (also known as the Municipal Government Building) is a six-floor neo-classical building in the Bund area of Shanghai, China.

 It served as the headquarters of the Shanghai branch of The Hongkong and Shanghai Banking Corporation from 1923 to 1955, and currently houses the Shanghai
Pudong Development Bank.

 The building is situated at number 12, the Bund.

 Designed by the British architecture firm Palmer & Turner Architects and Surveyors, construction of the building lasted from 5 May 1921 to 23 June 1923.
</item 6>

<item 7>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 7>

<item 8>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 8>

<item 9>
HSBC Building (Hong Kong)
HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC
Holdings.

 It is located along the southern side of Statue Square near the location of the old City Hall, Hong Kong (built in 1869, demolished in 1933).

 The previous HSBC building was built in 1935 and pulled down to make way for the current building.

 The address remains as 1 Queen's Road Central (the north facing side of the building was served by Des Voeux Road, which was seashore, making Queen's Road was
the main entrance, in contrast to modern day that usually accessed the bank from Des Voeux Road).

 The building can be reached from Exit K of Central MTR Station and facing Statue Square.
</item 9>

<item 10>
MiMA (building)
MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen
neighborhood of Manhattan, New York City.

 Ground was broken in 2007 and topping out occurred in early August 2010.

 It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on
floors 51 to 63, and a Yotel hotel on the lower levels.

 The building's height is 204 meters (670 feet).
</item 10>

<item 11>
655 Park Avenue
655 Park Avenue is a Georgian-style co-op residential building on Manhattan's Upper East Side, located on Park Avenue between 67th Street and 68th Street,
adjacent to the Park Avenue Armory.

 It was developed in 1924 by Dwight P. Robinson & Company.

 The building at 655 Park Avenue was designed by architects James Edwin Ruthven Carpenter, Jr., often referred to by the initials "J.E.R. Carpenter", and Mott
B. Schmidt.

 Carpenter is considered the leading architect for luxury residential high-rise buildings in New York City in the early 1900s, while Schmidt is known for his
buildings in the American Georgian Classical style, including Sutton Place and houses for New York City's society figures and business elite.
</item 11>

<item 12>
Park Avenue House
The Park Avenue House is a high rise residential building located at 2305 Park Avenue in the Park Avenue Historic District in Downtown Detroit, Michigan.

 It was listed on the National Register of Historic Places in 1996.

 It should not be confused with the nearby Park Avenue Hotel, which was demolished in 2015.
</item 12>

<item 13>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 13>

<item 14>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 14>

<item 15>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 15>

<item 16>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 16>

<item 17>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 17>

<item 18>
Woolworth Building
The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US
skyscraper.

 The original site for the building was purchased by F. W. Woolworth and his real estate agent Edward J. Hogan by April 15, 1910, from the Trenor Luther Park
Estate and other owners for $1.65 million.

 By January 18, 1911, Woolworth and Hogan had acquired the final site for the project, totaling $4.5 million.

 More than a century after its construction, it remains, at 241.4 m , one of the 100 tallest buildings in the United States as well as one of the 30 tallest
buildings in New York City.

 It has been a National Historic Landmark since 1966, and a New York City landmark since 1983.
</item 18>

<item 19>
Rubin Schron
Rubin Schron, who goes by Ruby, is a New York City real estate investor, landlord and the founder of Cammeby's International Group.

 He has a personal net worth of well over $10 billion, according to data company Real Capital Analytics.

 The portfolio of Cammeby's, which Schron founded in 1967, includes office buildings, market-rate and government-subsidized apartment complexes, nursing homes,
the 16-building complex in Sunset Park now known as Industry City, a stake in the bottom half of Woolworth Building and industrial properties scattered across
Long Island.

 In 2013, Schron made an unsolicited and unsuccessful offer to buy the Empire State Building for $2 billion, but he has not had problems closing many other
deals throughout his long career.

 In 2003, an investment group led by Schron paid $600 million for a portfolio of about 6,000 outer-borough apartments from Donald Trump.
</item 19>

<item 20>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 20>
=== END ITEM id=36c7216808c13661 ===

=== ITEM id=952967cf34175a27 ===
Gold sentences and facts:
Sentence 0: Shortwave radio is radio transmission using shortwave radio frequencies . There is no official definition of the band , but the range always includes all of the high frequency band ( HF ) , and generally extends from 1.7 -- 30 MHz ( 176.3 -- 10.0 m ) ; from the high end of the medium frequency band ( MF ) just above the mediumwave AM broadcast band , to the end of the HF band .
  Fact 0.0: Shortwave radio is radio transmission using shortwave radio frequencies.
  Fact 0.1: There is no official definition of the shortwave band.
  Fact 0.2: The shortwave band range always includes the high frequency band (HF).
  Fact 0.3: The shortwave band generally extends from 1.7 to 30 MHz (176.3 to 10.0 m).
  Fact 0.4: The shortwave band extends from the high end of the medium frequency band (MF), just above the mediumwave AM broadcast band.
  Fact 0.5: The shortwave band extends to the end of the HF band.
Sentence 1: Very little infrastructure is required for long - distance two - way communications using shortwave radio . All one needs is a pair of transceivers , each with an antenna , and a source of energy ( such as a battery , a portable generator , or the electrical grid ) . This makes shortwave radio one of the most robust means of communications , which can be disrupted only by interference or bad ionospheric conditions . Modern digital transmission modes such as MFSK and Olivia are even more robust , allowing successful reception of signals well below the noise floor of a conventional receiver .
  Fact 1.0: Very little infrastructure is required for long-distance two-way communication using shortwave radio.
  Fact 1.1: All one needs for shortwave radio communication is a pair of transceivers, each with an antenna.
  Fact 1.2: All one needs for shortwave radio communication is a source of energy, such as a battery, a portable generator, or the electrical grid.
  Fact 1.3: Shortwave radio is one of the most robust means of communications.
  Fact 1.4: Shortwave radio communications can be disrupted only by interference or bad ionospheric conditions.
  Fact 1.5: Modern digital transmission modes such as MFSK and Olivia are even more robust.
  Fact 1.6: Modern digital transmission modes such as MFSK and Olivia allow successful reception of signals well below the noise floor of a conventional receiver.

Retrieved items:
<item 1>
Shortwave generally refers to frequencies above 1.5 MHz; it replaced costly, inefficient long-wave systems for long-distance communication. Amateur experiments
in the 1920s established transoceanic contacts, leading to internationally allocated bands from 80 to 10 meters. Shortwave signals can travel worldwide by
reflecting off the ionosphere, though changing conditions can create reception “skip zones.” Uses include amateur radio, international broadcasting, time
signals, and clandestine broadcasts. Broadcast bands span roughly 2.
</item 1>

<item 2>
Shortwave uses varied transmitter power—from under 1 watt to over 500 kW—and specialized antennas; DRM band allocation discussions continue around its 10 kHz
format. It can be difficult for authorities to censor or monitor, and inexpensive radios provide anonymous access. However, power-line broadband can disrupt
reception. Its future is debated: critics call it costly and outdated, while supporters cite its value for religious broadcasting, restricted regions, and
disaster-hit areas where internet and local radio fail.
</item 2>

<item 3>
Shortwave listeners tune to international broadcasters such as the BBC World Service and Voice of America, or use internet-controlled receivers and online
streams as broadcasters reduce shortwave transmissions. Hobbyists collect QSL cards and other souvenirs. Shortwave’s distinctive, interference-prone sound has
inspired musicians: Holger Czukay, Kraftwerk’s *Radio-Activity*, and The The’s broadcasts. Satellite broadcasting has reduced demand for receivers, though many
stations remain. Digital Radio Mondiale could bring FM-like
</item 3>

<item 4>
Shortwave radio
Solar flares produce a large increase in D region ionization so high , sometimes for periods of several minutes , all skywave propagation is nonexistent . Types
of modulation ( edit ) Further information : Modulation National Panasonic R3000 analog shortwave receiver , circa 1965 Several different types of modulation
are used to impress information on a short - wave transmission . Amplitude modulation is the simplest type and the most commonly used for shortwave broadcasting
. The instantaneous amplitude of the carrier is controlled by the amplitude of the signal ( speech , or music , for example ) . At the receiver , a simple
detector recovers the desired modulation signal from the carrier . Single sideband transmission is a form of amplitude modulation but in effect filters the
result of modulation . An amplitude - modulated signal has frequency components both above and below the carrier frequency . If one set of these components is
eliminated as well as the residual carrier , only the remaining set is transmitted . This reduces power in the transmission , as roughly 2 / 3 of the energy
sent by an AM signal is unnecessary to recover the information contained on it . It also reduces `` bandwidth '' , enabling about one - half the carrier
frequency spectrum width to be used .
</item 4>

<item 5>
Shortwave radio
Shortwave radio - wikipedia Shortwave radio Jump to : navigation , search `` Shortwave '' redirects here . For other uses , see Shortwave ( disambiguation ) .
Grundig Satellit 400 solid - state , digital shortwave receiver , circa 1986 Shortwave radio is radio transmission using shortwave radio frequencies . There is
no official definition of the band , but the range always includes all of the high frequency band ( HF ) , and generally extends from 1.7 -- 30 MHz ( 176.3 --
10.0 m ) ; from the high end of the medium frequency band ( MF ) just above the mediumwave AM broadcast band , to the end of the HF band . Radio waves in the
shortwave band can be reflected or refracted from a layer of electrically charged atoms in the atmosphere called the ionosphere . Therefore , short waves
directed at an angle into the sky can be reflected back to Earth at great distances , beyond the horizon . This is called skywave or `` skip '' propagation .
</item 5>

<item 6>
Shortwave radio
On 10 October the Third National Radio Conference made three shortwave bands available to U.S. amateurs at 80 meters ( 3.75 MHz ) , 40 meters ( 7 MHz ) and 20
meters ( 14 MHz ) . These were allocated worldwide , while the 10 meter band ( 28 MHz ) was created by the Washington International Radiotelegraph Conference on
25 November 1927 . The 15 meter band ( 21 MHz ) was opened to amateurs in the United States on 1 May 1952 . Propagation characteristics ( edit ) Formation of a
skip zone Shortwave radio frequency energy is capable of reaching any location on the Earth as it is influenced by ionospheric reflection back to the earth by
the ionosphere , ( a phenomenon known as `` skywave propagation '' ) . A typical phenomenon of shortwave propagation is the occurrence of a skip zone where
reception fails . With a fixed working frequency , large changes in ionospheric conditions may create skip zones at night .
</item 6>

<item 7>
Shortwave radio
9 MHz 15 m 18.9 -- 19.02 MHz almost unused , could become a DRM band 13 m 21.45 -- 21.85 MHz 11 m 25.6 -- 26.1 MHz may be used for local DRM broadcasting
Although countries generally follow the table above , there may be small differences between countries or regions . For example , in the official bandplan of
the Netherlands , the 49 m band starts at 5.95 MHz , the 41 m band ends at 7.45 MHz , the 11 m band starts at 25.67 MHz , and the 120 , 90 and 60 m bands are
absent altogether . Additionally , international broadcasters sometimes operate outside the normal WRC - allocated bands or use off - channel frequencies . This
is done for practical reasons , or to attract attention in crowded bands ( 60m , 49m , 40m , 41m , 31m , 25m ) . The new digital audio broadcasting format for
shortwave DRM operates 10 kHz or 20 kHz channels .
</item 7>

<item 8>
Shortwave radio
The last WRC took place in 2007 . At WRC - 97 in 1997 , the following bands were allocated for international broadcasting . AM shortwave broadcasting channels
are allocated with a 5 kHz separation for traditional analog audio broadcasting . Metre Band Frequency Range Remarks 120 m 2.3 -- 2.495 MHz tropical band 90 m
3.2 -- 3.4 MHz tropical band 75 m 3.9 -- 4 MHz shared with the North American amateur radio 80m band 60 m 4.75 -- 5.06 MHz tropical band 49 m 5.9 -- 6.2 MHz 41
m 7.2 -- 7.6 MHz shared with the amateur radio 40m band 31 m 9.4 -- 9.9 MHz currently the most heavily used band 25 m 11.6 -- 12.2 MHz 22 m 13.57 -- 13.87 MHz
19 m 15.1 -- 15.8 MHz 16 m 17.48 -- 17.9 MHz 15 m 18.9 -- 19.02 MHz almost unused ,
</item 8>

<item 9>
Shortwave radio
Continuous wave ( CW ) is on - and - off keying of a carrier , used for Morse code communications and Hellschreiber facsimile - based teleprinter transmissions
. Narrow - band frequency modulation ( NBFM ) is used typically above 20 MHz . Because of the larger bandwidth required , NBFM is commonly used for VHF
communication . Regulations limit the bandwidth of a signal transmitted in the HF bands , and the advantages of frequency modulation are greatest if the FM
signal has a wide bandwidth . NBFM is limited to short - range transmissions due to the multiphasic distortions created by the ionosphere . Digital Radio
Mondiale ( DRM ) is a digital modulation for use on bands below 30 MHz . Radioteletype , fax , digital , slow - scan television and other systems use forms of
frequency - shift keying or audio subcarriers on a shortwave carrier . These generally require special equipment to decode , such as software on a computer
equipped with a sound card .
</item 9>

<item 10>
Shortwave radio
Contents ( hide ) 1 Frequency classifications 2 History 2.1 Development 2.2 Amateur use of shortwave propagation 3 Propagation characteristics 4 Types of
modulation 5 Users 6 Shortwave broadcasting 6.1 Frequency allocations 6.2 Advantages 6.3 Disadvantages 7 Shortwave listening 8 Shortwave broadcasts and music 9
Shortwave 's future 10 See also 11 References 12 External links Frequency classifications ( edit ) The widest popular definition of the shortwave frequency
interval is the ITU Region 1 ( EU + Africa + Russia ... ) definition , and is the span 1.6 -- 30 MHz , just above the medium wave band , which ends
approximately at 1.6 MHz .
</item 10>

<item 11>
Shortwave radio
Shortwave radio received its name because the wavelengths in this band are relatively shorter than 200 m ( 1,500 kHz ) which marked the original upper limit of
the medium frequency band first used for radio communications . The broadcast medium wave band now extends above the 200 m / 1,500 kHz limit , and the amateur
radio 1.8 MHz -- 2.0 MHz band ( known as the `` top band '' ) is the lowest - frequency band considered to be ' shortwave ' . Early long distance radio
telegraphy used long waves , below 300 kilohertz ( kHz ) . The drawbacks to this system included a very limited spectrum available for long distance
communication , and the very expensive transmitters , receivers and gigantic antennas that were required . It was also difficult to beam the radio wave
directionally with long wave , resulting in a major loss of power over long distances . Prior to the 1920s , the shortwave frequencies above 1.5 MHz were
regarded as useless for long distance communication and were designated in many countries for amateur use .
</item 11>

<item 12>
Shortwave radio
Users ( edit ) Portable shortwave receiver 's digital display tuned to the 75 meter band Some established users of the shortwave radio bands may include :
International broadcasting primarily by government - sponsored propaganda , international news ( for example , the BBC World Service ) or cultural stations to
foreign audiences : the most common use of all . Domestic broadcasting : to widely dispersed populations with few longwave , mediumwave and FM stations serving
them ; or for specialty political , religious and alternative media networks ; or of individual commercial and non-commercial paid broadcasts . Oceanic air
traffic control uses the HF / shortwave band for long distance communication to aircraft over the oceans and poles , which are far beyond the range of
traditional VHF frequencies . Modern systems also include satellite communications , such as ADS - C / CPDLC `` Utility '' stations transmitting messages not
intended for the general public , such as merchant shipping , marine weather , and ship - to - shore stations ; for aviation weather and air - to - ground
communications ; for military communications ; for long - distance governmental purposes , and for other non-broadcast communications .
</item 12>

<item 13>
Shortwave radio
See also ( edit ) ALLISS -- a very large rotatable antenna system used in international broadcasting Amateur radio -- also uses the shortwave bands , but with
power levels under 2 kW International broadcasting List of American shortwave broadcasters List of shortwave radio broadcasters Long wave Medium wave Shortwave
bands -- shortwave spectrum allocation shortwave relay station -- the fundamental way in which programmes are broadcast on shortwave SSB -- a method of radio
signal modulation References ( edit ) Jump up ^ Grundig Satellit 400 international / professional ShortWaveRadio.ch Jump up ^ Inconsistent article :
itwissen.info : KW ( Kurzwelle ) SW ( short wave ) Quote : `` ... Der KW - Frequenzbereich ( SW ) liegt zwischen 3 MHz und 30 MHz ( < - 1 . definition ) ...
Kurzwelle ist auch eine sendetechnische Bezeichnung für Rundfunk im Frequenzbereich zwischen 2 , 3 MHz und 26 , 1 MHz ( < - 2 .
</item 13>

<item 14>
Shortwave radio
As the BPL frequencies used overlap with shortwave bands , severe distortions can make listening to analog shortwave radio signals near power lines difficult or
impossible . Experts disagree on the future of shortwave . According to Andy Sennitt , former editor of the World Radio TV Handbook , `` shortwave is a legacy
technology , which is expensive and environmentally unfriendly . A few countries are hanging on to it , but most have faced up to the fact that the glory days
of shortwave have gone . Religious broadcasters will still use it because they are not too concerned with listening figures '' . However Thomas Witherspoon ,
editor of shortwave news site SWLingPost.com wrote that `` shortwave remains the most accessible international communications medium that still provides
listeners with the protection of complete anonymity '' . According to Nigel Fry , head of Distribution for the BBC World Service Group , `` I still see a place
for shortwave in the 21st century , especially for reaching areas of the world that are prone to natural disasters that destroy local broadcasting and Internet
infrastructure '' .
</item 14>

<item 15>
Shortwave uses continuous-wave (CW) keying for Morse and Hellschreiber. Narrow-band FM is generally used above 20 MHz, especially on VHF, because HF regulations
restrict bandwidth; ionospheric multipath distortion also limits NBFM to short-range use. Digital Radio Mondiale (DRM) operates below 30 MHz. Radioteletype,
fax, digital, and slow-scan TV use frequency-shift keying or audio subcarriers and usually need decoding software
</item 15>

<item 16>
Shortwave radio
There are some ongoing discussions with respect to specific band allocation for DRM , as it mainly transmitted in 10 kHz format . The power used by shortwave
transmitters ranges from less than one watt for some experimental and amateur radio transmissions to 500 kilowatts and higher for intercontinental broadcasters
and over-the - horizon radar . Shortwave transmitting centers often use specialized antenna designs ( like the ALLISS antenna technology ) to concentrate radio
energy at the target area . Advantages ( edit ) Soviet shortwave listener in Borisoglebsk , 1941 Shortwave does possess a number of advantages over newer
technologies , including the following : Difficulty of censoring programming by authorities in restrictive countries : unlike their relative ease in monitoring
the Internet , government authorities face technical difficulties monitoring which stations ( sites ) are being listened to ( accessed ) . For example , during
the attempted coup against Soviet President Mikhail Gorbachev , when his access to communications was limited ( e.g. his phones were cut off , etc . ) ,
Gorbachev was able to stay informed by means of the BBC World Service on shortwave . Low - cost shortwave radios are widely available in all but the most
repressive countries in the world .
</item 16>

<item 17>
Shortwave radio
The drawback is the receiver is more complicated , since it must re-create the carrier to recover the signal . Small errors in the detection process greatly
affect the pitch of the received signal . As a result , single sideband is not used for music or general broadcast . Single sideband is used for long - range
voice communications by ships and aircraft , Citizen 's Band , and amateur radio operators . Lower sideband ( LSB ) is generally used below 9 MHz and USB (
upper sideband ) above 9 MHz . Vestigal sideband transmits the carrier and one complete sideband , but filters out the other sideband . It is a compromise
between AM and SSB , enabing simple receivers to be used , but requires almost as much transmitter power as AM . One advantage is only half the bandwidth of an
AM signal is used . It can be heard in the transmission of certain radio time signal stations . Vestigial sideband is used for over the air Television
Broadcasts both analog and digital .
</item 17>

<item 18>
Shortwave radio
`` Short - Wave Radio Telephone is Success in Tests '' Popular Mechanics , July 1931 , mid page experiments carried out for the French and British governments
Que Escuchar en la Onda Corta en Español website Time signal stations Longwave BPC BPL BSF DCF77 JJY RBU RJH66 ( Beta ) RTZ MSF TDF WWVB Shortwave BPM BSF CHU
HD2IOA HLA JN53DV RWM ROA WWV WWVH ( Hawaii , USA ) YVTO VHF / FM / UHF RDS CT Satellite GPS BeiDou Galileo GLONASS IRNSS QZSS Defunct HBG NAA WWVL OMA OLB5 VNG
Y3S Analog and digital audio broadcasting Terrestrial Radio modulation AM FM COFDM Frequency allocations LW ( LF ) MW ( MF ) SW ( HF ) VHF ( low / mid / high )
L band ( UHF ) Digital systems CAM - D DAB / DAB+ DRM / DRM+ FMeXtra HD Radio CDR DVB - T2 Lite Satellite Frequency allocations C band K band L band S band
Digital systems ADR DAB - S DVB - SH S - DMB
</item 18>

<item 19>
Shortwave radio uses high-frequency signals, generally around 1.7–30 MHz, though definitions vary by region and application. Its waves can reflect off the
ionosphere and travel beyond the horizon through “skywave” or “skip” propagation. The term arose in early radio, when bands were classified by wavelength.
Shortwave is used for international broadcasting and amateur radio.
</item 19>

<item 20>
Shortwave radio (roughly 1.7–30 MHz) uses ionospheric skywave propagation to communicate worldwide beyond line of sight, supporting international broadcasting,
amateur radio, aviation, maritime, military, diplomatic, and clandestine communications. Inexpensive, portable receivers work without internet or satellites and
are valuable in emergencies and restricted regions, but urban electronics and power-line broadband cause interference, and audiences are declining. AM, SSB, CW,
DRM, and digital modes serve different needs;
</item 20>
=== END ITEM id=952967cf34175a27 ===

=== ITEM id=8f984767d8c1d2c4 ===
Gold sentences and facts:
Sentence 0: Coordinates : 90 ° N 0 ° W ﻿ / ﻿ 90 ° N - 0 ° E ﻿ / 90 ; - 0
  Fact 0.0: The coordinates are listed as 90 degrees N, 0 degrees W.
  Fact 0.1: The coordinates are listed as 90 degrees N, 0 degrees E.
  Fact 0.2: The coordinates are listed as 90, -0.
Sentence 1: The North Pole is the northernmost point on the Earth , lying diametrically opposite the South Pole . It defines geodetic latitude 90 ° North , as well as the direction of true north . At the North Pole all directions point south ; all lines of longitude converge there , so its longitude can be defined as any degree value . Along tight latitude circles , counterclockwise is east and clockwise is west . The North Pole is at the center of the Northern Hemisphere .
  Fact 1.0: The North Pole is the northernmost point on the Earth.
  Fact 1.1: The North Pole lies diametrically opposite the South Pole.
  Fact 1.2: The North Pole defines geodetic latitude 90 degrees North.
  Fact 1.3: The North Pole defines the direction of true north.
  Fact 1.4: At the North Pole all directions point south.
  Fact 1.5: At the North Pole all lines of longitude converge.
  Fact 1.6: The longitude of the North Pole can be defined as any degree value.
  Fact 1.7: Along tight latitude circles, counterclockwise is east.
  Fact 1.8: Along tight latitude circles, clockwise is west.
  Fact 1.9: The North Pole is at the center of the Northern Hemisphere.

Retrieved items:
<item 1>
North Pole
Exploration ( edit ) See also : Arctic exploration , Farthest North , List of Arctic expeditions , and List of firsts in the Geographic North Pole Pre-1900 (
edit ) Gerardus Mercator 's map of the North Pole from 1595 C.G. Zorgdragers map of the North Pole from 1720 As early as the 16th century , many prominent
people correctly believed that the North Pole was in a sea , which in the 19th century was called the Polynya or Open Polar Sea . It was therefore hoped that
passage could be found through ice floes at favorable times of the year . Several expeditions set out to find the way , generally with whaling ships , already
commonly used in the cold northern latitudes . One of the earliest expeditions to set out with the explicit intention of reaching the North Pole was that of
British naval officer William Edward Parry , who in 1827 reached latitude 82 ° 45 ′ North . In 1871 the Polaris expedition , a US attempt on the Pole led by
Charles Francis Hall , ended in disaster .
</item 1>

<item 2>
South Pole
The polar ice sheet is moving at a rate of roughly 10 metres per year in a direction between 37 ° and 40 ° west of grid north , down towards the Weddell Sea .
Therefore , the position of the station and other artificial features relative to the geographic pole gradually shift over time . The Geographic South Pole is
marked by a stake in the ice alongside a small sign ; these are repositioned each year in a ceremony on New Year 's Day to compensate for the movement of the
ice . The sign records the respective dates that Roald Amundsen and Robert F. Scott reached the Pole , followed by a short quotation from each man , and gives
the elevation as `` 9,301 FT . '' . A new marker stake is designed and fabricated each year by staff at the site . Ceremonial South Pole ( edit ) The Ceremonial
South Pole is an area set aside for photo opportunities at the South Pole Station . It is located some meters from the Geographic South Pole , and consists of a
metallic sphere on a short bamboo pole , surrounded by the flags of the original Antarctic Treaty signatory states .
</item 2>

<item 3>
Earth's magnetic field
The two poles wander independently of each other and are not directly opposite each other on the globe . They can migrate rapidly : movements of up to 40
kilometres ( 25 mi ) per year have been observed for the North Magnetic Pole . Over the last 180 years , the North Magnetic Pole has been migrating
northwestward , from Cape Adelaide in the Boothia Peninsula in 1831 to 600 kilometres ( 370 mi ) from Resolute Bay in 2001 . The magnetic equator is the line
where the inclination is zero ( the magnetic field is horizontal ) . The global definition of the Earth 's field is based on a mathematical model . If a line is
drawn through the center of the Earth , parallel to the moment of the best - fitting magnetic dipole , the two positions where it intersects the Earth 's
surface are called the North and South geomagnetic poles . If the Earth 's magnetic field were perfectly dipolar , the geomagnetic poles and magnetic dip poles
would coincide and compasses would point towards them . However , the Earth 's field has a significant non-dipolar contribution , so the poles do not coincide
and compasses do not generally point at either .
</item 3>

<item 4>
North Pole
Owing to its remoteness , the Pole is sometimes identified with a mysterious mountain of ancient Iranian tradition called Mount Qaf ( Jabal Qaf ) , the ``
farthest point of the earth '' . According to certain authors , the Jabal Qaf of Muslim cosmology is a version of Rupes Nigra , a mountain whose ascent , like
Dante 's climbing of the Mountain of Purgatory , represents the pilgrim 's progress through spiritual states . In Iranian theosophy , the heavenly Pole , the
focal point of the spiritual ascent , acts as a magnet to draw beings to its `` palaces ablaze with immaterial matter . '' See also ( edit ) Arctic portal
Arctic cooperation and politics Arctic Council Biome Celestial pole Ecliptic pole Inuit Circumpolar Council North Pole , Alaska Polaris Poles of astronomical
bodies Willem Barentsz Notes ( edit ) A.
</item 4>

<item 5>
Earth's magnetic field
The dipolar field accounts for 80 -- 90 % of the field in most locations . Magnetic poles ( edit ) Main article : Geomagnetic pole The movement of Earth 's
North Magnetic Pole across the Canadian arctic . Historically , the north and south poles of a magnet were first defined by the Earth 's magnetic field , not
vice versa , since one of the first uses for a magnet was as a compass needle . Its North pole was defined as the pole that would be attracted by the Earth 's
North Magnetic Pole when the magnet was suspended so it could turn freely . Since opposite poles attract , the North Magnetic Pole of the Earth is really the
south pole of its magnetic field ( the place where the field is directed downward into the Earth ) . The positions of the magnetic poles can be defined in at
least two ways : locally or globally . The local definition is the point where the magnetic field is vertical . This can be determined by measuring the
inclination . The inclination of the Earth 's field is 90 ° ( downwards ) at the North Magnetic Pole and - 90 ° ( upwards ) at the South Magnetic Pole .
</item 5>

<item 6>
North Pole
Along tight latitude circles , counterclockwise is east and clockwise is west . The North Pole is at the center of the Northern Hemisphere . While the South
Pole lies on a continental land mass , the North Pole is located in the middle of the Arctic Ocean amid waters that are almost permanently covered with
constantly shifting sea ice . This makes it impractical to construct a permanent station at the North Pole ( unlike the South Pole ) . However , the Soviet
Union , and later Russia , constructed a number of manned drifting stations on a generally annual basis since 1937 , some of which have passed over or very
close to the Pole . Since 2002 , the Russians have also annually established a base , Barneo , close to the Pole . This operates for a few weeks during early
spring . Studies in the 2000s predicted that the North Pole may become seasonally ice - free because of Arctic ice shrinkage , with timescales varying from 2016
to the late 21st century or later .
</item 6>

<item 7>
North Pole
6 km ) from the Pole . The ringed seal has also been seen at the Pole , and Arctic foxes have been observed less than 60 km ( 37 mi ) away at 89 ° 40 ′ N .
Birds seen at or very near the Pole include the snow bunting , northern fulmar and black - legged kittiwake , though some bird sightings may be distorted by the
tendency of birds to follow ships and expeditions . Fish have been seen in the waters at the North Pole , but these are probably few in number . A member of the
Russian team that descended to the North Pole seabed in August 2007 reported seeing no sea creatures living there . However , it was later reported that a sea
anemone had been scooped up from the seabed mud by the Russian team and that video footage from the dive showed unidentified shrimps and amphipods . Territorial
claims to the North Pole and Arctic regions ( edit ) Main article : Territorial claims in the Arctic Sunset over the North Pole at the International Dateline ,
2015 Currently , under international law , no country owns the North Pole or the region of the Arctic Ocean surrounding it .
</item 7>

<item 8>
South Pole
The Geographic South Pole is distinct from the South Magnetic Pole , the position of which is defined based on the Earth 's magnetic field . The South Pole is
at the center of the Southern Hemisphere . Contents ( hide ) 1 Geography 1.1 Ceremonial South Pole 1.2 Historic monuments 2 Exploration 2.1 Pre-1900 2.2 1900 --
1950 2.3 1950 -- present 3 Climate and day and night 4 Time 5 Flora and fauna 6 See also 7 References 8 External links Geography ( edit ) The Ceremonial South
Pole in 1998 . The Ceremonial South Pole as of February 2008 . For most purposes , the Geographic South Pole is defined as the southern point of the two points
where the Earth 's axis of rotation intersects its surface ( the other being the Geographic North Pole ) . However , the Earth 's axis of rotation is actually
subject to very small `` wobbles '' ( polar motion ) , so this definition is not adequate for very precise work .
</item 8>

<item 9>
South Pole
South Pole - wikipedia South Pole Jump to : navigation , search This article is about the Geographic South Pole . For other uses , see South Pole (
disambiguation ) . Coordinates : 90 ° S 180 ° E ﻿ / ﻿ 90 ° S 180 ° E ﻿ / - 90 ; 180 The Geographic South Pole . ( The flag used on the flagpole is
interchangeable . ) Image taken by NASA showing Antarctica and the South Pole in 2005 . South Geographic Pole South Magnetic Pole ( 2007 ) South Geomagnetic
Pole ( 2005 ) South Pole of Inaccessibility The South Pole , also known as the Geographic South Pole or Terrestrial South Pole , is one of the two points where
the Earth 's axis of rotation intersects its surface . It is the southernmost point on the surface of the Earth and lies on the opposite side of the Earth from
the North Pole . Situated on the continent of Antarctica , it is the site of the United States Amundsen -- Scott South Pole Station , which was established in
1956 and has been permanently staffed since that year .
</item 9>

<item 10>
North Pole
This claim has not been relinquished , but was not consistently pressed until 2013 . Cultural associations ( edit ) In some children 's Western cultures , the
geographic North Pole is described as the location of Santa Claus ' workshop and residence , although the depictions have been inconsistent between the
geographic and magnetic North Pole . Canada Post has assigned postal code H0H 0H0 to the North Pole ( referring to Santa 's traditional exclamation of `` Ho ho
ho ! '' ) . This association reflects an age - old esoteric mythology of Hyperborea that posits the North Pole , the otherworldly world - axis , as the abode of
God and superhuman beings . The popular figure of the pole - dwelling Santa Claus thus functions as an archetype of spiritual purity and transcendence . As
Henry Corbin has documented , the North Pole plays a key part in the cultural worldview of Sufism and Iranian mysticism . `` The Orient sought by the mystic ,
the Orient that can not be located on our maps , is in the direction of the north , beyond the north . ''
</item 10>

<item 11>
North Pole
North Pole - wikipedia North Pole Jump to : navigation , search For other uses , see North Pole ( disambiguation ) . Not to be confused with North Magnetic Pole
. Coordinates : 90 ° N 0 ° W ﻿ / ﻿ 90 ° N - 0 ° E ﻿ / 90 ; - 0 An azimuthal projection showing the Arctic Ocean and the North Pole . The map also shows the 75th
parallel north and 60th parallel north . Sea ice at the North Pole in 2006 The North Pole , also known as the Geographic North Pole or Terrestrial North Pole ,
is ( subject to the caveats explained below ) defined as the point in the Northern Hemisphere where the Earth 's axis of rotation meets its surface . The North
Pole is the northernmost point on the Earth , lying diametrically opposite the South Pole . It defines geodetic latitude 90 ° North , as well as the direction
of true north . At the North Pole all directions point south ; all lines of longitude converge there , so its longitude can be defined as any degree value .
Along tight latitude circles , counterclockwise is east and clockwise is west .
</item 11>

<item 12>
North Pole
There is no permanent human presence at the North Pole and no particular time zone has been assigned . Polar expeditions may use any time zone that is
convenient , such as Greenwich Mean Time , or the time zone of the country from which they departed . Climate ( edit ) Arctic ice shrinkages of 2007 compared to
2005 and also compared to the 1979 -- 2000 average . Main article : Climate of the Arctic See also : Climate change in the Arctic The North Pole is
substantially warmer than the South Pole because it lies at sea level in the middle of an ocean ( which acts as a reservoir of heat ) , rather than at altitude
on a continental land mass . Despite being an ice cap , it shares some characteristics with a tundra climate ( ETf ) due to the July and August temperatures
peaking just above freezing . Winter temperatures at the North Pole can range from about − 50 to − 13 ° C ( − 58 to 9 ° F ) , averaging around − 31 ° C ( − 24 °
F ) .
</item 12>

<item 13>
North Pole
The sea depth at the North Pole has been measured at 4,261 m ( 13,980 ft ) by the Russian Mir submersible in 2007 and at 4,087 m ( 13,410 ft ) by USS Nautilus
in 1958 . The nearest land is usually said to be Kaffeklubben Island , off the northern coast of Greenland about 700 km ( 430 mi ) away , though some perhaps
semi permanent gravel banks lie slightly closer . The nearest permanently inhabited place is Alert in the Qikiqtaaluk Region , Nunavut , Canada , which is
located 817 km ( 508 mi ) from the Pole . Contents ( hide ) 1 Precise definition 2 Exploration 2.1 Pre-1900 2.2 1900 -- 40 2.3 1940 -- 2000 2.4 21st century
2.4. 1 2007 descent to the North Pole seabed 2.4. 2 MLAE 2009 Expedition 2.4.
</item 13>

<item 14>
South Pole
The geographic coordinates of the South Pole are usually given simply as 90 ° S , since its longitude is geometrically undefined and irrelevant . When a
longitude is desired , it may be given as 0 ° . At the South Pole , all directions face north . For this reason , directions at the Pole are given relative to
`` grid north '' , which points northwards along the prime meridian . Along tight latitude circles , clockwise is east , and counterclockwise is west , opposite
to the North Pole . The Geographic South Pole is located on the continent of Antarctica ( although this has not been the case for all of Earth 's history
because of continental drift ) . It sits atop a featureless , barren , windswept and icy plateau at an altitude of 2,835 metres ( 9,301 ft ) above sea level ,
and is located about 1,300 km ( 800 mi ) from the nearest open sea at Bay of Whales . The ice is estimated to be about 2,700 metres ( 9,000 ft ) thick at the
Pole , so the land surface under the ice sheet is actually near sea level .
</item 14>

<item 15>
South Pole
0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst (
precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 ) Time ( edit ) In most places on Earth , local time is determined by
longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the sun is roughly at its
highest ) . This line of reasoning fails at the South Pole , where the sun rises and sets only once per year , and all lines of longitude , and hence all time
zones , converge . There is no a priori reason for placing the South Pole in any particular time zone , but as a matter of practical convenience the Amundsen --
Scott South Pole Station keeps New Zealand Time ( UTC + 12 ) .
</item 15>

<item 16>
North Pole
^ Data is from a Greenlandic Weather Station at 83 ° 38 ′ N 033 ° 22 ′ W ﻿ / ﻿ 83.633 ° N 33.367 ° W ﻿ / 83.633 ; - 33.367 ﻿ ( Greenlandic Weather Station )
located 709 km ( 441 mi ) from the North Pole . References ( edit ) Jump up ^ Black , Richard ( 8 April 2001 ) . New warning on Arctic sea ice melt . BBC Jump
up ^ Ljunggren , David ( 5 March 2009 ) . Arctic summer ice could vanish by 2013 : expert . Reuters Jump up ^ Russian sub plants flag at North Pole , Reuters ,
2 August 2007 Jump up ^ Андерсон , Уильям Роберт ( 1965 ) . `` '' Наутилус '' у Северного полюса `` . Воениздат . Retrieved 12 January 2012 . Jump up ^ Mouton ,
M.W. ( 1968 ) . The International Regime of the Polar Regions .
</item 16>

<item 17>
North Pole
2 MLAE 2009 Expedition 2.4. 3 MLAE 2013 Expedition 3 Day and night 4 Time 5 Climate 6 Flora and fauna 7 Territorial claims to the North Pole and Arctic regions
8 Cultural associations 9 See also 10 Notes 11 References 12 Further reading 13 External links Precise definition ( edit ) See also : Polar motion The Earth 's
axis of rotation -- and hence the position of the North Pole -- was commonly believed to be fixed ( relative to the surface of the Earth ) until , in the 18th
century , the mathematician Leonhard Euler predicted that the axis might `` wobble '' slightly . Around the beginning of the 20th century astronomers noticed a
small apparent `` variation of latitude , '' as determined for a fixed point on Earth from the observation of stars . Part of this variation could be attributed
to a wandering of the Pole across the Earth 's surface , by a range of a few metres . The wandering has several periodic components and an irregular component .
</item 17>

<item 18>
North Pole
Finding the North Pole . The Lyons press . ISBN 1 - 59228 - 072 - 2 . CS1 maint : Multiple names : authors list ( link ) Pal , Christopher ( 2002 ) . The Oddest
Place on Earth : Rediscovering the North Pole . Writer 's Showcase . ISBN 0 - 595 - 21454 - 1 . Fairfield , William ( 1885 ) . Paradise Found a Cradle of the
Human Race at the North Pole a Study of the Prehistoric World . Houghton , Mifflin . ISBN 0 - 665 - 37759 - 2 . External links ( edit ) Wikimedia Commons has
media related to North Pole . Arctic Council The Northern Forum North Pole Web Cam FAQ on the Arctic and the North Pole Daylight , Darkness and Changing of the
Seasons at the North Pole Video of the Nuclear Icebreaker Yamal visiting the North Pole in 2001 Polar Discovery : North Pole Observatory Expedition Polar
exploration Arctic Ocean History Expeditions Research stations Farthest North North Pole Barentsz Hudson Marmaduke Carolus Parry North Magnetic Pole J. Ross
J.C.
</item 18>

<item 19>
North Pole
Although verified at the time by a committee of the National Geographic Society , this claim has since been undermined by the 1996 revelation that Byrd 's long
- hidden diary 's solar sextant data ( which the NGS never checked ) consistently contradict his June 1926 report 's parallel data by over 100 mi ( 160 km ) .
The secret report 's alleged en - route solar sextant data were inadvertently so impossibly overprecise that he excised all these alleged raw solar observations
out of the version of the report finally sent to geographical societies five months later ( while the original version was hidden for 70 years ) , a realization
first published in 2000 by the University of Cambridge after scrupulous refereeing . According to Standish , `` Anyone who is acquainted with the facts and has
any amount of logical reasoning can not avoid the conclusion that neither Cook , nor Peary , nor Byrd reached the North Pole ; and they all knew it . '' The
first consistent , verified , and scientifically convincing attainment of the Pole was on 12 May 1926 , by Norwegian explorer Roald Amundsen and his US sponsor
Lincoln Ellsworth from the airship Norge .
</item 19>

<item 20>
North Pole
The direction of the Earth 's axial tilt , as well as its angle relative to the plane of the Earth 's orbit around the sun , remains very nearly constant over
the course of a year ( both change very slowly over long time periods ) . At northern midsummer the North Pole is facing towards the sun to its maximum extent .
As the year progresses and the Earth moves around the sun , the North Pole gradually turns away from the sun until at midwinter it is facing away from the Sun
to its maximum extent . A similar sequence is observed at the South Pole , with a six - month time difference . Time ( edit ) In most places on Earth , local
time is determined by longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the
sun is roughly at its highest ) . This line of reasoning fails at the North Pole , where the sun rises and sets only once per year , and all lines of longitude
, and hence all time zones , converge . There is no permanent human presence at the North Pole and no particular time zone has been assigned .
</item 20>
=== END ITEM id=8f984767d8c1d2c4 ===

=== ITEM id=07775e8fcfc7c381 ===
Gold sentences and facts:
Sentence 0: MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen neighborhood of Manhattan, New York City.
  Fact 0.0: MiMA stands for 'Middle of Manhattan'.
  Fact 0.1: MiMA is a mixed-use building.
  Fact 0.2: MiMA is located at 450 West 42nd Street.
  Fact 0.3: MiMA is located between Dyer and 10th Avenues.
  Fact 0.4: MiMA is located in the Hell's Kitchen neighborhood of Manhattan, New York City.
Sentence 1:  Ground was broken in 2007 and topping out occurred in early August 2010.
  Fact 1.0: Ground was broken on MiMA in 2007.
  Fact 1.1: Topping out of MiMA occurred in early August 2010.
Sentence 2:  It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on floors 51 to 63, and a Yotel hotel on the lower levels.
  Fact 2.0: MiMA was designed by the Miami-based architecture firm of Arquitectonica.
  Fact 2.1: MiMA has 43 floors of luxury rentals on floors 7 to 50.
  Fact 2.2: MiMA has twelve floors of condominiums on floors 51 to 63.
  Fact 2.3: MiMA has a Yotel hotel on the lower levels.
Sentence 3:  The building's height is 204 meters (670 feet).
  Fact 3.0: The height of MiMA is 204 meters (670 feet).
Sentence 4: 270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan, New York City.
  Fact 4.0: 270 Park Avenue is also known as the JPMorgan Chase Tower.
  Fact 4.1: 270 Park Avenue was formerly known as the Union Carbide Building.
  Fact 4.2: 270 Park Avenue is a high-rise office building.
  Fact 4.3: 270 Park Avenue is located in Midtown Manhattan, New York City.

Retrieved items:
<item 1>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 1>

<item 2>
Park Avenue House
The Park Avenue House is a high rise residential building located at 2305 Park Avenue in the Park Avenue Historic District in Downtown Detroit, Michigan.

 It was listed on the National Register of Historic Places in 1996.

 It should not be confused with the nearby Park Avenue Hotel, which was demolished in 2015.
</item 2>

<item 3>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 3>

<item 4>
655 Park Avenue
655 Park Avenue is a Georgian-style co-op residential building on Manhattan's Upper East Side, located on Park Avenue between 67th Street and 68th Street,
adjacent to the Park Avenue Armory.

 It was developed in 1924 by Dwight P. Robinson & Company.

 The building at 655 Park Avenue was designed by architects James Edwin Ruthven Carpenter, Jr., often referred to by the initials "J.E.R. Carpenter", and Mott
B. Schmidt.

 Carpenter is considered the leading architect for luxury residential high-rise buildings in New York City in the early 1900s, while Schmidt is known for his
buildings in the American Georgian Classical style, including Sutton Place and houses for New York City's society figures and business elite.
</item 4>

<item 5>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 5>

<item 6>
Robert B. Atwood Building
The Robert B. Atwood Building is an office building located at 550 West 7th Avenue in Downtown Anchorage, Alaska.

 The building houses government offices for the State of Alaska.

 Standing at 20 stories and 81 m (265 ft), it is the second-tallest building in Alaska.

 The building was formerly known as the "Bank of America Center".

 Together with the slightly taller Conoco-Phillips Building, the skyscraper defines Anchorage's skyline.
</item 6>

<item 7>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 7>

<item 8>
Woolworth Building
The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US
skyscraper.

 The original site for the building was purchased by F. W. Woolworth and his real estate agent Edward J. Hogan by April 15, 1910, from the Trenor Luther Park
Estate and other owners for $1.65 million.

 By January 18, 1911, Woolworth and Hogan had acquired the final site for the project, totaling $4.5 million.

 More than a century after its construction, it remains, at 241.4 m , one of the 100 tallest buildings in the United States as well as one of the 30 tallest
buildings in New York City.

 It has been a National Historic Landmark since 1966, and a New York City landmark since 1983.
</item 8>

<item 9>
JPMorgan Chase
JPMorgan Chase & Co. is a U.S. multinational banking and financial services holding company headquartered in New York City.

 It is the largest bank in the United States, the world's sixth largest bank by total assets, with total assets of US$2.5 trillion, and the world's second most
valuable bank by market capitalization, after ICBC.

 It is a major provider of financial services, and according to "Forbes" magazine is the world's sixth largest public company based upon a composite ranking.

 The hedge fund unit of JPMorgan Chase is the second largest hedge fund in the United States.

 The company was formed in 2000, when Chase Manhattan Corporation merged with J.P. Morgan & Co.
</item 9>

<item 10>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 10>

<item 11>
MiMA (building)
MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen
neighborhood of Manhattan, New York City.

 Ground was broken in 2007 and topping out occurred in early August 2010.

 It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on
floors 51 to 63, and a Yotel hotel on the lower levels.

 The building's height is 204 meters (670 feet).
</item 11>

<item 12>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 12>

<item 13>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 13>

<item 14>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 14>

<item 15>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 15>

<item 16>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 16>

<item 17>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 17>

<item 18>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 18>

<item 19>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 19>

<item 20>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 20>
=== END ITEM id=07775e8fcfc7c381 ===
