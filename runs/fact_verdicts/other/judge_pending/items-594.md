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

=== ITEM id=6d7d9bc8a1f827c4 ===
Gold sentences and facts:
Sentence 0: "Love Incredible" is a song by Norwegian DJ and record producer Cashmere Cat, featuring vocals by Cuban-American singer Camila Cabello.
  Fact 0.0: 'Love Incredible' is a song by Norwegian DJ and record producer Cashmere Cat.
  Fact 0.1: 'Love Incredible' features vocals by Cuban-American singer Camila Cabello.
Sentence 1:  It was released on 17 February 2017 through Interscope and Mad Love as the third single from his debut album, "9".
  Fact 1.0: 'Love Incredible' was released on 17 February 2017.
  Fact 1.1: 'Love Incredible' was released through Interscope and Mad Love.
  Fact 1.2: 'Love Incredible' was the third single from the debut album '9' of Cashmere Cat.
Sentence 2:  An imprint of Interscope Geffen A&M Records, its parent company is Universal Music Group, a subsidiary of Vivendi S.A.
  Fact 2.0: An imprint of Interscope Geffen A&M Records has Universal Music Group as its parent company.
  Fact 2.1: Universal Music Group is a subsidiary of Vivendi S.A.

Retrieved items:
<item 1>
Interscope Records
Interscope Records is an American major record label.

 An imprint of Interscope Geffen A&M Records, its parent company is Universal Music Group, a subsidiary of Vivendi S.A.
</item 1>

<item 2>
Breathing Your Love
"Breathing Your Love" is a song by the Swedish singer Darin featuring vocals by singer Kat DeLuna and the first single from "Flashback".

 The song co-written by Darin with RedOne, Bilal Hajji and Novel was released to radio stations and as a digital download in Sweden on 8 October 2008.

 The single was released in Finland and is also the first single from Darin to be released in the United Kingdom in January 2010.

 In October 2009 Swedish astronaut Christer Fuglesang took 2 copies of the single into space with him, as his daughter is a Darin fan, a photo of the disc can
be seen with earth in the distance can be found on the official Darin website.
</item 2>

<item 3>
Stay the Night (Zedd song)
"Stay the Night" is a song by Russian-German electronic dance music producer Zedd, from the deluxe edition (2013) of his debut studio album, "Clarity " (2012).

 It features vocals from Hayley Williams, the lead singer of American rock group Paramore.

 The song was written by Zedd, Williams, Benjamin Eli Hanna, and Carah Faye.

 "Stay the Night" was released to digital retailers on September 10, 2013, by Interscope Records as the lead single off the deluxe edition of "Clarity", and the
fourth overall single from the album.
</item 3>

<item 4>
Just a Little Time
Just a Little Time is an album by Lynsey de Paul.

 It was originally released in 30 September 1994 on the Music Deluxe (catalogue number MSCD9) label but has since been released on the Tring International PLC
label (catalogue number JHD128) and on Arc Records/The Magic Collection (Catalogue number MEC 949080).

 All of the songs on the album are written or co-written by de Paul.

 The songs "Sugar Me", Getting a Drag", "Storm in a Teacup and "Dancing on a Saturday Night" are radical re-recordings of her earlier hits performed in an
updated and uptempo fashion.

 "Won't Somebody Dance with Me" is still performed as a ballad, but has been updated and extended with an extra refrain.

 Never before released songs on the album include the ballads "Words Don't Mean A Thing" and title track "Just a Little Time" as well as the more uptempo
"Instant Love" and "Now & Then".
</item 4>

<item 5>
Hoodlum (soundtrack)
Hoodlum is the soundtrack to the 1997 American crime drama film "Hoodlum".

 It was released on August 12, 1997 by Interscope Records and consisted of a blend of hip hop and R&B music.

 The soundtrack peaked at 94 on the "Billboard" 200 and 23 on the Top R&B Albums and contained Mobb Deep's single "Hoodlum" which went to 29 on the Hot Rap
Singles.
</item 5>

<item 6>
Dirty Dancer
"Dirty Dancer" is a song by Spanish recording artist Enrique Iglesias and American recording artist Usher, recorded for Iglesias' sixth studio album,
"Euphoria", and included on Usher's EP "Versus".

 A remix of the song, which features American rapper Lil Wayne and American singer Nayer, was released on 9 May 2011 by Universal Music Group as the sixth
single from "Euphoria".

 Written by the two singers with Evan Bogart, Erika Nuri and David Quiñones and producer RedOne, "Dirty Dancer" is a dance-pop song with rave music influences.
</item 6>

<item 7>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 7>

<item 8>
Manimal Vinyl
Manimal Vinyl is a Calabasas based record label founded in 2006 by experimental musician and fashion stylist, Paul Beahan.

 They were originally known as a psychedelic folk label that makes semi-annual tribute records for worldwide charities, having eventually switched to dance
music and progressive underground.

 They are the label who has release debut records from act ranging from Warpaint to Bat for Lashes and exclusive singles from Moby, Duran Duran, Carla Bruni,
Edward Sharpe and the Magnetic Zeros.

 In 2008, they founded the annual Manimal Festival in Pioneertown, California which ran from 2008-2010.

 The festival has featured line-ups with Edward Sharpe and the Magnetic Zeros, Warpaint, Ariel Pink and papercranes.

 Manimal has offices in Los Angeles and New York City.
</item 8>

<item 9>
Bigtop Records
Bigtop Records was an American record label started by music executive Johnny Bienstock and the major music publisher Hill & Range Music and was co-owned along
with Big Top Record Distributors (sic).

 Hit artists included Del Shannon, Johnny and the Hurricanes, Lou Johnson, Sammy Turner, Don and Juan, and Toni Fisher.

 Big Top Record Distributors also distributed Paul Case's Dunes Records label in the early 60's, which had hits from Ray Peterson ("Corrina, Corrina") and
Curtis Lee ("Pretty Little Angel Eyes"), both records produced by Phil Spector.

 Bell Records briefly distributed Bigtop prior to the label closing, around 1965.

 "Bigtop" also released two Mad Magazine music parody themed albums; "Mad Twists Rock 'N' Roll" and "Fink Along With Mad" in 1963.
</item 9>

<item 10>
Love in Motion (song)
"Love in Motion" is the first new material released by the Australian rock synthpop band Icehouse as a 7" vinyl single-only in October 1981 on Regular Records
for the Australian market.

 The band had been known as Flowers until 27 June 1981 after which they changed their name to Icehouse, they had signed to Chrysalis Records and most of
Flowers' material was released under the new name into Europe, UK and US markets.

 "Love in Motion" peaked at #10 on the Australian singles charts.

 The B-side, "Goodnight, Mr. Matthews" was included on the 1982 album "Primitive Man" with "Love in Motion" included on the Chrysalis Records US / European
versions of the album, the UK 1983 version of the album was re-titled "Love in Motion".
</item 10>

<item 11>
Paracadute
Paracadute is a record company owned by OK Go.

 OK Go left their previous record company, EMI, because of a disagreement between the band and the label.

 OK Go reissued their album, Of the Blue Colour of the Sky, with Paracadute taking care of the promotion and distribution of the album reissues.

 OK Go's lead singer, Damian Kulash, announced the new label in a video posted to the band's YouTube channel.
</item 11>

<item 12>
Recess Records
Recess Records is an independent record label founded in 1989 with the release of F.Y.P's "Extra Credit", an 11 song 7-inch record.

 Label founder Todd Congelliere (frontman for F.Y.P and Toys That Kill) originally created the label as a vehicle to release F.Y.P's material.

 Congelliere promoted "Extra Credit" by running classified ads in Berkeley based Maximum Rocknroll fanzine and going to skateboard contests.

 He quickly sold his initial pressing of 500 copies.

 In between touring the U.S., Europe, and Japan, Congelliere began releasing records for fellow punk rock and DIY bands, eventually having a roster of close to
20 artists on his label.

 Pinhead Gunpowder, fronted by Green Day frontman Billie Joe Armstrong, announced in April 2008 that a new 7" single from the band would be released on Recess
Records in late May 2008.
</item 12>

<item 13>
Kinetic Records
The label was distributed by Reprise/Warner Bros.

 Records from its inception until 2001, when Kinetic switched distribution to BMG.

 The latter eventually absorbed the label during the merger with Sony Music.
</item 13>

<item 14>
Kiss (Carly Rae Jepsen album)
Kiss is the second studio album by Canadian recording artist Carly Rae Jepsen.

 It was released on September 14, 2012, by 604, Schoolboy and Interscope Records.

 After her debut, "Tug of War" (2008), which managed to receive success in Canada but was never released worldwide, "Kiss" became Jepsen's first internationally
released album.

 Songs on the album are in the nu-disco, dance-pop, and teen pop genres, drawing inspiration from The Cars, Madonna, and Swedish performer, Robyn.

 Featuring production from a wide collection of producers including Dallas Austin, Josh Ramsay, and Redfoo, the album features a track with guest vocals from
Justin Bieber.
</item 14>

<item 15>
Gallo Record Company
Gallo Record Company is the largest (and oldest independent) record label in South Africa.

 It is based in Johannesburg, South Africa, and is owned by Times Media Group (formerly Johnnic Communications and Avusa).

 The current Gallo Record Company is a hybrid of two rival South African record labels between the 1940s and 1980s: the original Gallo Africa (1926–85) and
G.R.C. (Gramophone Record Company, 1939–85).

 In 1985 Gallo Africa acquired G.R.C.; as a result, Gallo Africa became known as "Gallo-GRC".

 Five years after the acquisition, the company was renamed "Gallo Record Company".
</item 15>

<item 16>
Fantasy Records
Fantasy Records is an American record company and label founded by brothers Max and Sol Weiss in 1949.

 The early years of the company were dedicated to issuing recordings by jazz pianist Dave Brubeck, who was also one of its investors, but the label is known
more for its recordings of comedian Lenny Bruce, jazz musician Vince Guaraldi, and the rock band Creedence Clearwater Revival.
</item 16>

<item 17>
Encore (Eminem album)
Encore (stylized as ƎNCORE) is the fifth studio album by American rapper Eminem.

 It was released by Aftermath Entertainment, Shady Records, and Interscope Records.

 Its release was set for November 16, 2004, but was moved up to November 12 (coincidentally, exactly eight years to the day since his debut album, "Infinite",
was released) after the album was leaked to the Internet.

 "Encore" sold 710,000 copies in its first three days, and went on to sell over 1.5 million copies in its first two weeks of release in the United States,
certified quadruple-platinum that mid-December.

 Nine months after its release, worldwide sales of the album stood at 11 million copies.

 By December 2016, the album had sold over 5 million copies in the United States and more than 23 million copies worldwide.
</item 17>

<item 18>
American Record Corporation
American Record Corporation (ARC), also referred to as American Record Company, American Recording Corporation, or (erroneously) as ARC Records, was an American
record company.

 It resulted from the merger in 1929 of three companies: the Cameo Record Corporation (which owned Cameo, Lincoln and Romeo Records), the Pathé Phonograph and
Radio Corporation (which owned Actuelle, Pathé, and Perfect), and the Plaza Music Company (which owned Banner, Domino, Jewel, Oriole, and Regal).
</item 18>

<item 19>
Love Incredible
"Love Incredible" is a song by Norwegian DJ and record producer Cashmere Cat, featuring vocals by Cuban-American singer Camila Cabello.

 It was released on 17 February 2017 through Interscope and Mad Love as the third single from his debut album, "9".
</item 19>

<item 20>
Incredible Connection
Incredible Connection (Pty) Ltd is the largest consumer electronics and IT retailer in South Africa.

 On 15 December 1998, Incredible Connection was acquired by Connection Group Holdings Limited and now operates as subsidiary of that company, itself a
subsidiary of JD Group Limited.

 As of 2005, Incredible Connection has 34 retail outlets in South Africa, and in 2002 it was reported to hold 45% of the IT retail market in the country.
</item 20>
=== END ITEM id=6d7d9bc8a1f827c4 ===

=== ITEM id=dbc3d04fbac5c978 ===
Gold sentences and facts:
Sentence 0: Callability -- Some bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds . Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the issuer can repay the bonds early , but only at a high cost .
  Fact 0.0: Some bonds give the issuer the right to repay the bond before the maturity date on the call dates.
  Fact 0.1: Bonds that give the issuer this right are referred to as callable bonds.
  Fact 0.2: Most callable bonds allow the issuer to repay the bond at par.
  Fact 0.3: With some bonds, the issuer has to pay a premium, called the call premium.
  Fact 0.4: Call premiums are mainly the case for high-yield bonds.
  Fact 0.5: High-yield bonds have very strict covenants that restrict the issuer in its operations.
  Fact 0.6: To be free from these covenants, the issuer can repay high-yield bonds early.
  Fact 0.7: Repaying high-yield bonds early to be free from covenants is possible only at a high cost.

Retrieved items:
<item 1>
Bond (finance)
The most common types of bonds include municipal bonds and corporate bonds . The bond is a debt security , under which the issuer owes the holders a debt and (
depending on the terms of the bond ) is obliged to pay them interest ( the coupon ) or to repay the principal at a later date , termed the maturity date .
Interest is usually payable at fixed intervals ( semiannual , annual , sometimes monthly ) . Very often the bond is negotiable , that is , the ownership of the
instrument can be transferred in the secondary market . This means that once the transfer agents at the bank medallion stamp the bond , it is highly liquid on
the secondary market . Thus a bond is a form of loan or IOU : the holder of the bond is the lender ( creditor ) , the issuer of the bond is the borrower (
debtor ) , and the coupon is the interest . Bonds provide the borrower with external funds to finance long - term investments , or , in the case of government
bonds , to finance current expenditure . Certificates of deposit ( CDs ) or short - term commercial paper are considered to be money market instruments and not
bonds : the main difference is the length of the term of the instrument .
</item 1>

<item 2>
Bond (finance)
An alternative process for bond issuance , which is commonly used for smaller issues and avoids this cost , is the private placement bond . Bonds sold directly
to buyers may not be tradeable in the bond market . Historically an alternative practice of issuance was for the borrowing government authority to issue bonds
over a period of time , usually at a fixed price , with volumes sold on a particular day dependent on market conditions . This was called a tap issue or bond
tap . Features ( edit ) Principal ( edit ) 1978 $1,000 U.S. Treasury Bond Nominal , principal , par , or face amount is the amount on which the issuer pays
interest , and which , most commonly , has to be repaid at the end of the term . Some structured bonds can have a redemption amount which is different from the
face amount and can be linked to performance of particular assets . Maturity ( edit ) The issuer has to repay the nominal amount on the maturity date . As long
as all due payments have been made , the issuer has no further obligations to the bond holders after the maturity date .
</item 2>

<item 3>
Bond (finance)
Since the payments are fixed , a decrease in the market price of the bond means an increase in its yield . When the market interest rate rises , the market
price of bonds will fall , reflecting investors ' ability to get a higher interest rate on their money elsewhere -- perhaps by purchasing a newly issued bond
that already features the newly higher interest rate . This does not affect the interest payments to the bondholder , so long - term investors who want a
specific amount at the maturity date do not need to worry about price swings in their bonds and do not suffer from interest rate risk . Bonds are also subject
to various other risks such as call and prepayment risk , credit risk , reinvestment risk , liquidity risk , event risk , exchange rate risk , volatility risk ,
inflation risk , sovereign risk and yield curve risk . Again , some of these will only affect certain classes of investors . Price changes in a bond will
immediately affect mutual funds that hold these bonds . If the value of the bonds in their trading portfolio falls , the value of the portfolio also falls .
</item 3>

<item 4>
Bond (finance)
For other uses , see Bond ( disambiguation ) . Securities Securities ( show ) Banknote Bond Debenture Derivative Stock Markets ( show ) Stock market Commodity
market Foreign exchange market Futures exchange Over-the - counter market ( OTC ) Spot market Bonds by coupon ( show ) Fixed rate bond Floating rate note
Inflation - indexed bond Perpetual bond Zero - coupon bond Commercial paper Bonds by issuer ( show ) Corporate bond Government bond Municipal bond Pfandbrief
Equities ( stocks ) ( show ) Stock Share Initial public offering ( IPO ) Short selling Investment funds ( show ) Mutual fund Closed - end fund Exchange - traded
fund ( ETF ) Hedge fund Index fund Segregated fund Structured finance ( show ) Securitization Agency security Asset - backed security Mortgage - backed security
Commercial mortgage - backed security Residential mortgage - backed security Tranche Collateralized debt obligation Collateralized fund obligation
Collateralized mortgage obligation Credit - linked note Unsecured debt Derivatives ( show ) Forward Futures Option Swap Warrant Credit derivative Hybrid
security In finance , a bond is an instrument of indebtedness of the bond issuer to the holders . The most common types of bonds include municipal bonds and
corporate bonds .
</item 4>

<item 5>
Bond (finance)
government . Receipt for temporary bonds for the state of Kansas issued in 1922 Other indexed bonds , for example equity - linked notes and bonds indexed on a
business indicator ( income , added value ) or on a country 's GDP . Asset - backed securities are bonds whose interest and principal payments are backed by
underlying cash flows from other assets . Examples of asset - backed securities are mortgage - backed securities ( MBSs ) , collateralized mortgage obligations
( CMOs ) and collateralized debt obligations ( CDOs ) . Subordinated bonds are those that have a lower priority than other bonds of the issuer in case of
liquidation . In case of bankruptcy , there is a hierarchy of creditors . First the liquidator is paid , then government taxes , etc . The first bond holders in
line to be paid are those holding what is called senior bonds . After they have been paid , the subordinated bond holders are paid . As a result , the risk is
higher . Therefore , subordinated bonds usually have a lower credit rating than senior bonds . The main examples of subordinated bonds can be found in bonds
issued by banks , and asset - backed securities .
</item 5>

<item 6>
Bond (finance)
A variation are stepped - coupon bonds , whose coupon increases during the life of the bond . Floating rate notes ( FRNs , floaters ) have a variable coupon
that is linked to a reference rate of interest , such as Libor or Euribor . For example , the coupon may be defined as three - month USD LIBOR + 0.20 % . The
coupon rate is recalculated periodically , typically every one or three months . Zero - coupon bonds ( zeros ) pay no regular interest . They are issued at a
substantial discount to par value , so that the interest is effectively rolled up to maturity ( and usually taxed as such ) . The bondholder receives the full
principal amount on the redemption date . An example of zero coupon bonds is Series E savings bonds issued by the U.S. government . Zero - coupon bonds may be
created from fixed rate bonds by a financial institution separating ( `` stripping off '' ) the coupons from the principal . In other words , the separated
coupons and the final principal payment of the bond may be traded separately . See IO ( Interest Only ) and PO ( Principal Only ) .
</item 6>

<item 7>
Bond (finance)
The security firm takes the risk of being unable to sell on the issue to end investors . Primary issuance is arranged by bookrunners who arrange the bond issue
, have direct contact with investors and act as advisers to the bond issuer in terms of timing and price of the bond issue . The bookrunner is listed first
among all underwriters participating in the issuance in the tombstone ads commonly used to announce bonds to the public . The bookrunners ' willingness to
underwrite must be discussed prior to any decision on the terms of the bond issue as there may be limited demand for the bonds . In contrast , government bonds
are usually issued in an auction . In some cases , both members of the public and banks may bid for bonds . In other cases , only market makers may bid for
bonds . The overall rate of return on the bond depends on both the terms of the bond and the price paid . The terms of the bond , such as the coupon , are fixed
in advance and the price is determined by the market . In the case of an underwritten bond , the underwriters will charge a fee for underwriting .
</item 7>

<item 8>
Bond (finance)
The net proceeds that the issuer receives are thus the issue price , less issuance fees . The market price of the bond will vary over its life : it may trade at
a premium ( above par , usually because market interest rates have fallen since issue ) , or at a discount ( price below par , if market rates have risen or
there is a high probability of default on the bond ) . Others ( edit ) Indentures and Covenants -- An indenture is a formal debt agreement that establishes the
terms of a bond issue , while covenants are the clauses of such an agreement . Covenants specify the rights of bondholders and the duties of issuers , such as
actions that the issuer is obligated to perform or is prohibited from performing . In the U.S. , federal and state securities and commercial laws apply to the
enforcement of these agreements , which are construed by courts as contracts between issuers and bondholders . The terms may be changed only with great
difficulty while the bonds are outstanding , with amendments to the governing document generally requiring approval by a majority ( or super-majority ) vote of
the bondholders .
</item 8>

<item 9>
Bond (finance)
The name `` coupon '' arose because in the past , paper bond certificates were issued which had coupons attached to them , one for each interest payment . On
the due dates the bondholder would hand in the coupon to a bank in exchange for the interest payment . Interest can be paid at different frequencies : generally
semi-annual , i.e. every 6 months , or annual . Bond issued by the Dutch East India Company in 1623 Yield ( edit ) The yield is the rate of return received from
investing in the bond . It usually refers either to The current yield , or running yield , which is simply the annual interest payment divided by the current
market price of the bond ( often the clean price ) . The yield to maturity , or redemption yield , which is a more useful measure of the return of the bond .
This takes into account the current market price , and the amount and timing of all remaining coupon payments and of the repayment due on maturity . It is
equivalent to the internal rate of return of a bond . Credit quality ( edit ) The quality of the issue refers to the probability that the bondholders will
receive the amounts promised at the due dates .
</item 9>

<item 10>
Bond (finance)
average life Yield curve Yield spread Yield to maturity Z - spread Securitized products Asset - backed security Collateralized debt obligation Collateralized
mortgage obligation Commercial mortgage - backed security Mortgage - backed security Bond options Callable bond Convertible bond Embedded option Exchangeable
bond Extendible bond Puttable bond Institutions Commercial Mortgage Securities Association ( CMSA ) International Capital Market Association ( ICMA ) Securities
Industry and Financial Markets Association ( SIFMA ) Corporate finance and investment banking Capital structure Convertible debt Exchangeable debt Mezzanine
debt Pari passu Preferred equity Second lien debt Senior debt Senior secured debt Shareholder loan Stock Subordinated debt Warrant Transactions ( terms /
conditions ) Equity offerings At - the - market offering Book building Bookrunner Corporate spin - off Equity carve - out Follow - on offering Greenshoe Reverse
Initial public offering Private placement Public offering Rights issue Seasoned equity offering Secondary market offering Underwriting Mergers and acquisitions
Buy side Control premium Demerger Divestment Drag - along right Management due diligence Managerial entrenchment Minority discount Pitch book Pre-emption right
Proxy fight Post-merger integration Sell side Shareholder rights plan Special - purpose entity Special situation Squeeze out Staggered board of directors Stock
swap Super-majority amendment Tag - along right
</item 10>

<item 11>
Bond (finance)
The length of time until the maturity date is often referred to as the term or tenure or maturity of a bond . The maturity can be any length of time , although
debt securities with a term of less than one year are generally designated money market instruments rather than bonds . Most bonds have a term of up to 30 years
. Some bonds have been issued with terms of 50 years or more , and historically there have been some issues with no maturity date ( irredeemable ) . In the
market for United States Treasury securities , there are three categories of bond maturities : short term ( bills ) : maturities between one and five years ;
medium term ( notes ) : maturities between six and twelve years ; long term ( bonds ) : maturities longer than twelve years . Coupon ( edit ) The coupon is the
interest rate that the issuer pays to the holder . Usually this rate is fixed throughout the life of the bond . It can also vary with a money market index ,
such as LIBOR , or it can be even more exotic .
</item 11>

<item 12>
Bond (finance)
A European callable has only one call date . This is a special case of a Bermudan callable . An American callable can be called at any time until the maturity
date . A death put is an optional redemption feature on a debt instrument allowing the beneficiary of the estate of a deceased bondholder to put ( sell ) the
bond back to the issuer at face value in the event of the bondholder 's death or legal incapacitation . This is also known as a `` survivor 's option '' .
Sinking fund provision of the corporate bond indenture requires a certain portion of the issue to be retired periodically . The entire bond issue can be
liquidated by the maturity date ; if not , the remainder is called balloon maturity . Issuers may either pay to trustees , which in turn call randomly selected
bonds in the issue , or , alternatively , purchase bonds in open market , then return them to trustees . Bonds are often identified by its international
securities identification number , or ISIN , which is a 12 digit alphanumeric code that uniquely identifies debt securities .
</item 12>

<item 13>
Bond (finance)
Bonds and stocks are both securities , but the major difference between the two is that ( capital ) stockholders have an equity stake in a company ( that is ,
they are owners ) , whereas bondholders have a creditor stake in the company ( that is , they are lenders ) . Being a creditor , bondholders have priority over
stockholders . This means they will be repaid in advance of stockholders , but will rank behind secured creditors , in the event of bankruptcy . Another
difference is that bonds usually have a defined term , or maturity , after which the bond is redeemed , whereas stocks typically remain outstanding indefinitely
. An exception is an irredeemable bond , such as a consol , which is a perpetuity , that is , a bond with no maturity .
</item 13>

<item 14>
Bond (finance)
This will depend on a wide range of factors . High - yield bonds are bonds that are rated below investment grade by the credit rating agencies . As these bonds
are riskier than investment grade bonds , investors expect to earn a higher yield . These bonds are also called junk bonds . Market price ( edit ) The market
price of a tradable bond will be influenced , amongst other factors , by the amounts , currency and timing of the interest payments and capital repayment due ,
the quality of the bond , and the available redemption yield of other comparable bonds which can be traded in the markets . The price can be quoted as clean or
dirty . `` Dirty '' includes the present value of all future cash flows , including accrued interest , and is most often used in Europe . `` Clean '' does not
include accrued interest , and is most often used in the U.S. The issue price at which investors buy the bonds when they are first issued will typically be
approximately equal to the nominal amount . The net proceeds that the issuer receives are thus the issue price , less issuance fees .
</item 14>

<item 15>
Bond (finance)
In other words , the person who has the paper certificate can claim the value of the bond . Often they are registered by a number to prevent counterfeiting ,
but may be traded like cash . Bearer bonds are very risky because they can be lost or stolen . Especially after federal income tax began in the United States ,
bearer bonds were seen as an opportunity to conceal income or assets . U.S. corporations stopped issuing bearer bonds in the 1960s , the U.S. Treasury stopped
in 1982 , and state and local tax - exempt bearer bonds were prohibited in 1983 . Registered bond is a bond whose ownership ( and any subsequent purchaser ) is
recorded by the issuer , or by a transfer agent . It is the alternative to a Bearer bond . Interest payments , and the principal upon maturity are sent to the
registered owner . A government bond , also called Treasury bond , is issued by a national government and is not exposed to default risk . It is characterized
as the safest bond , with the lowest interest rate . A treasury bond is backed by the `` full faith and credit '' of the relevant government .
</item 15>

<item 16>
Bond (finance)
See IO ( Interest Only ) and PO ( Principal Only ) . High - yield bonds ( junk bonds ) are bonds that are rated below investment grade by the credit rating
agencies . As these bonds are riskier than investment grade bonds , investors expect to earn a higher yield . Convertible bonds let a bondholder exchange a bond
to a number of shares of the issuer 's common stock . These are known as hybrid securities , because they combine equity and debt features . Exchangeable bonds
allows for exchange to shares of a corporation other than the issuer . Inflation - indexed bonds ( linkers ) ( US ) or Index - linked bond ( UK ) , in which the
principal amount and the interest payments are indexed to inflation . The interest rate is normally lower than for fixed rate bonds with a comparable maturity (
this position briefly reversed itself for short - term UK bonds in December 2008 ) . However , as the principal amount grows , the payments increase with
inflation . The United Kingdom was the first sovereign issuer to issue inflation linked gilts in the 1980s . Treasury Inflation - Protected Securities ( TIPS )
and I - bonds are examples of inflation linked bonds issued by the U.S.
</item 16>

<item 17>
Bond (finance)
Optionality : Occasionally a bond may contain an embedded option ; that is , it grants option - like features to the holder or the issuer : Callability -- Some
bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds .
Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is
mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the
issuer can repay the bonds early , but only at a high cost . Putability -- Some bonds give the holder the right to force the issuer to repay the bond before the
maturity date on the put dates ; see put option . These are referred to as retractable or putable bonds . Call dates and put dates -- the dates on which
callable and putable bonds can be redeemed early . There are four main categories : A Bermudan callable has several call dates , usually coinciding with coupon
dates .
</item 17>

<item 18>
Bond (finance)
Book - entry bond is a bond that does not have a paper certificate . As physically processing paper bonds and interest coupons became more expensive , issuers (
and banks that used to collect coupon interest for depositors ) have tried to discourage their use . Some book - entry bond issues do not offer the option of a
paper certificate , even to investors who prefer them . Lottery bonds are issued by European and other states . Interest is paid as on a traditional fixed rate
bond , but the issuer will redeem randomly selected individual bonds within the issue according to a schedule . Some of these redemptions will be for a higher
value than the face value of the bond . War bond is a bond issued by a government to fund military operations during wartime . This type of bond has low return
rate . Serial bond is a bond that matures in installments over a period of time . In effect , a $100,000 , 5 - year serial bond would mature in a $20,000
annuity over a 5 - year interval . Revenue bond is a special type of municipal bond distinguished by its guarantee of repayment solely from revenues generated
by a specified revenue - generating entity associated with the purpose of the bonds .
</item 18>

<item 19>
Bond (finance)
situation Squeeze out Staggered board of directors Stock swap Super-majority amendment Tag - along right Takeover Reverse Tender offer Leverage Debt
restructuring Debtor - in - possession financing Financial sponsor Leveraged buyout Leveraged recapitalization High - yield debt Private equity Project finance
Valuation Accretion / dilution analysis Adjusted present value Associate company Business valuation Conglomerate discount Cost of capital Weighted average
Discounted cash flow Economic Value Added Enterprise value Fairness opinion Financial modeling Free cash flow Free cash flow to equity Market value added
Minority interest Modigliani -- Miller theorem Net present value Pure play Real options Residual income Stock valuation Sum - of - the - parts analysis Tax
shield Terminal value Valuation using multiples List of investment banks Outline of finance Debt Instruments Bonds Corporate Debenture Government Municipal
Loans Business loan Consumer lending Loan shark Payday loan Predatory lending Usury Management Bankruptcy Consolidation Management plan Relief Restructuring
Debt - snowball method Debtor - in - possession ( DIP ) financing Loan guarantee Collection Evasion Bad debt Charge - off Collection agency Compliance Debt
bondage Debtors ' prison Distraint Garnishment Phantom debt Strategic default Tax refund interception Markets Consumer Corporate Government Municipal Venture
Buyer Deposit account Fixed income Money market Securitization
</item 19>

<item 20>
Bond (finance)
The latter are often issued in tranches . The senior tranches get paid back first , the subordinated tranches later . Covered bonds are backed by cash flows
from mortgages or public sector assets . Contrary to asset - backed securities the assets for such bonds remain on the issuers balance sheet . Perpetual bonds
are also often called perpetuities or ' Perps ' . They have no maturity date . The most famous of these are the UK Consols , which are also known as Treasury
Annuities or Undated Treasuries . Some of these were issued back in 1888 and still trade today , although the amounts are now insignificant . Some ultra-long -
term bonds ( sometimes a bond can last centuries : West Shore Railroad issued a bond which matures in 2361 ( i.e. 24th century ) are virtually perpetuities from
a financial point of view , with the current value of principal near zero . Bearer bond is an official certificate issued without a named holder . In other
words , the person who has the paper certificate can claim the value of the bond .
</item 20>
=== END ITEM id=dbc3d04fbac5c978 ===

=== ITEM id=cccfafc51e4ce1a9 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 107 `` Watch Me '' Jann Turner Shonda Rhimes October 5 , 2017 ( 2017 - 10 - 05 ) 701 5.52 108 `` Pressing the Flesh '' Tony Goldwyn Matt Byrne October 12 , 2017 ( 2017 - 10 - 12 ) 702 5.00 109 `` Day 101 '' Scott Foley Zahir McGhee October 19 , 2017 ( 2017 - 10 - 19 ) 703 4.70 110 `` Lost Girls '' Nicole Rubio Ameni Rozsa & Austin Guzman October 26 , 2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 ) 705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 - 01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 , 2018 ( 2018 - 01 - 25 ) 708 TBD 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD 117 11 `` Army of One '' TBA TBA February 8 , 2018 ( 2018 - 02 - 08 ) 711 TBD 118 12 TBA TBA TBA March 1 , 2018 ( 2018 - 03 - 01 ) TBA TBD
  Fact 0.0: Episode 107 overall is titled 'Watch Me'.
  Fact 0.1: Episode 107 overall was directed by Jann Turner.
  Fact 0.2: Episode 107 overall was written by Shonda Rhimes.
  Fact 0.3: Episode 107 overall originally aired on October 5, 2017.
  Fact 0.4: Episode 107 overall has production code 701.
  Fact 0.5: Episode 107 overall had 5.52 million U.S. viewers.
  Fact 0.6: Episode 108 overall is titled 'Pressing the Flesh'.
  Fact 0.7: Episode 108 overall was directed by Tony Goldwyn.
  Fact 0.8: Episode 108 overall was written by Matt Byrne.
  Fact 0.9: Episode 108 overall originally aired on October 12, 2017.
  Fact 0.10: Episode 108 overall has production code 702.
  Fact 0.11: Episode 108 overall had 5.00 million U.S. viewers.
  Fact 0.12: Episode 109 overall is titled 'Day 101'.
  Fact 0.13: Episode 109 overall was directed by Scott Foley.
  Fact 0.14: Episode 109 overall was written by Zahir McGhee.
  Fact 0.15: Episode 109 overall originally aired on October 19, 2017.
  Fact 0.16: Episode 109 overall has production code 703.
  Fact 0.17: Episode 109 overall had 4.70 million U.S. viewers.
  Fact 0.18: Episode 110 overall is titled 'Lost Girls'.
  Fact 0.19: Episode 110 overall was directed by Nicole Rubio.
  Fact 0.20: Episode 110 overall was written by Ameni Rozsa and Austin Guzman.
  Fact 0.21: Episode 110 overall originally aired on October 26, 2017.
  Fact 0.22: Episode 110 overall has production code 704.
  Fact 0.23: Episode 110 overall had 4.88 million U.S. viewers.
  Fact 0.24: Episode 111 overall is episode 5 of its season and is titled 'Adventures in Babysitting'.
  Fact 0.25: Episode 111 overall was directed by Oliver Bokelberg.
  Fact 0.26: Episode 111 overall was written by Serveriano Canales and Tia Napolitano.
  Fact 0.27: Episode 111 overall originally aired on November 2, 2017.
  Fact 0.28: Episode 111 overall has production code 705.
  Fact 0.29: Episode 111 overall had 4.89 million U.S. viewers.
  Fact 0.30: Episode 112 overall is episode 6 of its season and is titled 'Vampires and Bloodsuckers'.
  Fact 0.31: Episode 112 overall was directed by Jann Turner.
  Fact 0.32: Episode 112 overall was written by Chris Van Dusen and Tia Napolitano.
  Fact 0.33: Episode 112 overall originally aired on November 9, 2017.
  Fact 0.34: Episode 112 overall has production code 706.
  Fact 0.35: Episode 112 overall had 5.00 million U.S. viewers.
  Fact 0.36: Episode 113 overall is episode 7 of its season and is titled 'Something Borrowed'.
  Fact 0.37: Episode 113 overall was directed by Sharat Raju.
  Fact 0.38: Episode 113 overall was written by Mark Fish.
  Fact 0.39: Episode 113 overall originally aired on November 16, 2017.
  Fact 0.40: Episode 113 overall has production code 707.
  Fact 0.41: Episode 113 overall had 4.97 million U.S. viewers.
  Fact 0.42: Episode 114 overall is episode 8 of its season and is titled 'Robin'.
  Fact 0.43: Episode 114 overall was directed by Daryn Okada.
  Fact 0.44: Episode 114 overall was written by Juan Carlos Fernandez.
  Fact 0.45: Episode 114 overall originally aired on January 18, 2018.
  Fact 0.46: Episode 114 overall has production code 709.
  Fact 0.47: Episode 114 overall had 5.17 million U.S. viewers.
  Fact 0.48: Episode 115 overall is episode 9 of its season and is titled 'Good People'.
  Fact 0.49: Episode 115 overall was directed by Nzingha Stewart.
  Fact 0.50: Episode 115 overall was written by Shonda Rhimes, Jess Brownell and Nicholas Nardini.
  Fact 0.51: Episode 115 overall originally aired on January 25, 2018.
  Fact 0.52: Episode 115 overall has production code 708.
  Fact 0.53: Episode 115 overall has U.S. viewership listed as TBD.
  Fact 0.54: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 0.55: Episode 116 overall has its director listed as TBA.
  Fact 0.56: Episode 116 overall has its writer listed as TBA.
  Fact 0.57: Episode 116 overall originally aired on February 1, 2018.
  Fact 0.58: Episode 116 overall has production code 710.
  Fact 0.59: Episode 116 overall has U.S. viewership listed as TBD.
  Fact 0.60: Episode 117 overall is episode 11 of its season and is titled 'Army of One'.
  Fact 0.61: Episode 117 overall has its director listed as TBA.
  Fact 0.62: Episode 117 overall has its writer listed as TBA.
  Fact 0.63: Episode 117 overall originally aired on February 8, 2018.
  Fact 0.64: Episode 117 overall has production code 711.
  Fact 0.65: Episode 117 overall has U.S. viewership listed as TBD.
  Fact 0.66: Episode 118 overall is episode 12 of its season.
  Fact 0.67: Episode 118 overall has its title, director, and writer listed as TBA.
  Fact 0.68: Episode 118 overall originally aired on March 1, 2018.
  Fact 0.69: Episode 118 overall has its production code listed as TBA.
  Fact 0.70: Episode 118 overall has U.S. viewership listed as TBD.
Sentence 1: 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD
  Fact 1.0: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 1.1: Episode 116 overall has its director listed as TBA.
  Fact 1.2: Episode 116 overall has its writer listed as TBA.
  Fact 1.3: Episode 116 overall originally aired on February 1, 2018.
  Fact 1.4: Episode 116 overall has production code 710.
  Fact 1.5: Episode 116 overall has U.S. viewership listed as TBD.

Retrieved items:
<item 1>
List of Scandal episodes
2014 ( 2014 - 04 - 17 ) 318 10.57 Season 4 ( 2014 -- 15 ) ( edit ) Main article : Scandal ( season 4 ) No . overall No. in season Title Directed by Written by
Original air date Prod . code U.S. viewers ( millions ) 48 `` Randy , Red , Superfreak and Julia '' Tom Verica Shonda Rhimes September 25 , 2014 ( 2014 - 09 -
25 ) 401 11.96 49 `` The State of the Union '' Allison Liddi - Brown Heather Mitchell October 2 , 2014 ( 2014 - 10 - 02 ) 402 10.34 50 `` Inside the Bubble ''
Randy Zisk Matt Byrne October 9 , 2014 ( 2014 - 10 - 09 ) 403 9.52 51 `` Like Father , Like Daughter '' Paul McCrane Mark Fish October 16 , 2014 ( 2014 - 10 -
16 ) 404A 9.
</item 1>

<item 2>
List of Scandal episodes
2015 ( 2015 - 03 - 12 ) 413 8.24 63 16 `` It 's Good to Be Kink '' Paul McCrane Matt Byrne March 19 , 2015 ( 2015 - 03 - 19 ) 414 7.79 64 17 `` Put a Ring on It
'' Regina King Chris Van Dusen March 26 , 2015 ( 2015 - 03 - 26 ) 415 8.06 65 18 `` Honor Thy Father '' Jeannot Szwarc Severiano Canales April 2 , 2015 ( 2015 -
04 - 02 ) 416 7.27 66 19 `` I 'm Just a Bill '' Debbie Allen Raamla Mohamed April 16 , 2015 ( 2015 - 04 - 16 ) 417 7.86 67 20 `` First Lady Sings the Blues ''
David Rodriguez Paul William Davies April 23 , 2015 ( 2015 - 04 - 23 ) 418 7.
</item 2>

<item 3>
List of Scandal episodes
2012 ( 2012 - 05 - 17 ) 107 7.33 Season 2 ( 2012 -- 13 ) ( edit ) Main article : Scandal ( season 2 ) No . overall No. in season Title Directed by Written by
Original air date Prod . code U.S. viewers ( millions ) 8 `` White Hat 's Off '' Tom Verica Jenna Bans September 27 , 2012 ( 2012 - 09 - 27 ) 201 6.74 9 `` The
Other Woman '' Stephen Cragg Heather Mitchell October 4 , 2012 ( 2012 - 10 - 04 ) 202 6.56 10 `` Hunting Season '' Ron Underwood Matt Byrne October 18 , 2012 (
2012 - 10 - 18 ) 203 6.17 11 `` Beltway Unbuckled '' Mark Tinker Mark Fish October 25 , 2012 ( 2012 - 10 - 25 ) 204 6.11 12 5 `` All Roads Lead to Fitz '' Steve
Robin Raamla Mohamed November 8 ,
</item 3>

<item 4>
List of Scandal episodes
2014 ( 2014 - 10 - 16 ) 404A 9.90 52 5 `` The Key '' Paul McCrane Chris Van Dusen October 23 , 2014 ( 2014 - 10 - 23 ) 404B 9.98 53 6 `` An Innocent Man ''
Jeannot Szwarc Zahir McGhee October 30 , 2014 ( 2014 - 10 - 30 ) 405 9.32 54 7 `` Baby Made a Mess '' Oliver Bokelberg Jenna Bans November 6 , 2014 ( 2014 - 11
- 06 ) 406 9.82 55 8 `` The Last Supper '' Julie Anne Robinson Allan Heinberg November 13 , 2014 ( 2014 - 11 - 13 ) 407 10.05 56 9 `` Where the Sun Do n't Shine
'' Tony Goldwyn Mark Wilding November 20 , 2014 ( 2014 - 11 - 20 ) 408 10.14 57 10 `` Run '' Tom Verica Shonda Rhimes January 29 ,
</item 4>

<item 5>
List of Scandal episodes
2015 ( 2015 - 09 - 24 ) May 12 , 2016 ( 2016 - 05 - 12 ) 16 10.68 6 16 January 26 , 2017 ( 2017 - 01 - 26 ) May 18 , 2017 ( 2017 - 05 - 18 ) 30 8.16 7 18
October 5 , 2017 ( 2017 - 10 - 05 ) April 19 , 2018 ( 2018 - 04 - 19 ) N / A N / A Episodes ( edit ) Season 1 ( 2012 ) ( edit ) Main article : Scandal ( season
1 ) No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) `` Sweet Baby '' Paul McGuigan Shonda Rhimes
April 5 , 2012 ( 2012 - 04 - 05 ) 101 7.33 `` Dirty Little Secrets '' Roxann Dawson Heather Mitchell April 12 ,
</item 5>

<item 6>
List of Scandal episodes
2013 ( 2013 - 03 - 21 ) 216 8.51 24 17 `` Snake in the Garden '' Ron Underwood Raamla Mohamed March 28 , 2013 ( 2013 - 03 - 28 ) 217 7.97 25 18 `` Molly , You
in Danger , Girl '' Tom Verica Chris Van Dusen April 4 , 2013 ( 2013 - 04 - 04 ) 218 8.04 26 19 `` Seven Fifty - Two '' Allison Liddi - Brown Mark Fish April 25
, 2013 ( 2013 - 04 - 25 ) 219 7.90 27 20 `` A Woman Scorned '' Tony Goldwyn Zahir McGhee May 2 , 2013 ( 2013 - 05 - 02 ) 220 8.07 28 21 `` Any Questions ? ''
</item 6>

<item 7>
List of Scandal episodes
2017 ( 2017 - 05 - 18 ) 616 5.23 Season 7 ( 2017 -- 18 ) ( edit ) Main article : Scandal ( season 7 ) No . overall No. in season Title Directed by Written by
Original air date Prod . code U.S. viewers ( millions ) 107 `` Watch Me '' Jann Turner Shonda Rhimes October 5 , 2017 ( 2017 - 10 - 05 ) 701 5.52 108 ``
Pressing the Flesh '' Tony Goldwyn Matt Byrne October 12 , 2017 ( 2017 - 10 - 12 ) 702 5.00 109 `` Day 101 '' Scott Foley Zahir McGhee October 19 , 2017 ( 2017
- 10 - 19 ) 703 4.70 110 `` Lost Girls '' Nicole Rubio Ameni Rozsa & Austin Guzman October 26 , 2017 ( 2017 - 10 - 26 ) 704 4.
</item 7>

<item 8>
List of Scandal episodes
2012 ( 2012 - 11 - 08 ) 205 6.06 13 6 `` Spies Like Us '' Bethany Rooney Chris Van Dusen November 15 , 2012 ( 2012 - 11 - 15 ) 206 6.02 14 7 `` Defiance '' Tom
Verica Peter Noah November 29 , 2012 ( 2012 - 11 - 29 ) 207 6.64 15 8 `` Happy Birthday , Mr. President '' Oliver Bokelberg Shonda Rhimes December 6 , 2012 (
2012 - 12 - 06 ) 208 7.39 16 9 `` Blown Away '' Jessica Yu Mark Wilding December 13 , 2012 ( 2012 - 12 - 13 ) 209 7.14 17 10 `` One for the Dog '' Steve Robin
Heather Mitchell January 10 , 2013 ( 2013 - 01 - 10 ) 210 8.37 18 11 `` A Criminal , a Whore ,
</item 8>

<item 9>
List of Scandal episodes
2016 ( 2016 - 03 - 10 ) 512 5.97 83 14 `` I See You '' Paris Barclay Matt Byrne March 17 , 2016 ( 2016 - 03 - 17 ) 513 6.31 84 15 `` Pencils Down '' Regina King
Chris Van Dusen March 24 , 2016 ( 2016 - 03 - 24 ) 514 6.15 85 16 `` The Miseducation of Susan Ross '' Scott Foley Raamla Mohamed March 31 , 2016 ( 2016 - 03 -
31 ) 516 6.44 86 17 `` Thwack ! ''
</item 9>

<item 10>
List of Scandal episodes
List of Scandal episodes - wikipedia List of Scandal episodes Jump to : navigation , search Scandal is an American political thriller television series created
by Shonda Rhimes , which premiered on ABC on April 5 , 2012 . Kerry Washington stars as Olivia Pope , a former White House Communications Director who leaves to
start her own crisis management firm , Pope and Associates , where she works to keep the secrets and protect the public images of the country 's most powerful
and elite . On staff at the new firm are fresh - faced lawyer Quinn Perkins ( Katie Lowes ) ; smooth talking litigator Harrison Wright ( Columbus Short ) ;
investigator Abby Whelan ( Darby Stanchfield ) ; and computer hacker with a CIA past Huck ( Guillermo Diaz ) . The show also focuses on President of the United
States Fitzgerald Grant ( Tony Goldwyn ) ; First Lady Mellie Grant ( Bellamy Young ) ; White House Chief of Staff Cyrus Beene ( Jeff Perry ) ; Vice President
and eventual presidential candidate Sally Langston ( Kate Burton ) ; U.S.
</item 10>

<item 11>
List of Scandal episodes
37 18 11 `` A Criminal , a Whore , an Idiot and a Liar '' Stephen Cragg Mark Fish January 17 , 2013 ( 2013 - 01 - 17 ) 211 7.93 19 12 `` Truth or Consequences
'' Jeannot Szwarc Peter Noah January 31 , 2013 ( 2013 - 01 - 31 ) 212 8.09 20 13 `` Nobody Likes Babies '' Tom Verica Mark Wilding February 7 , 2013 ( 2013 - 02
- 07 ) 213 8.14 21 14 `` Whiskey Tango Foxtrot '' Mark Tinker Matt Byrne February 14 , 2013 ( 2013 - 02 - 14 ) 214 8.02 22 15 `` Boom Goes the Dynamite '' Randy
Zisk Jenna Bans February 21 , 2013 ( 2013 - 02 - 21 ) 215 7.68 23 16 `` Top of the Hour '' Steve Robin Heather Mitchell March 21 , 2013 ( 2013 - 03 - 21 ) 216
8.
</item 11>

<item 12>
List of Scandal episodes
May 26 , 2016 . Retrieved May 27 , 2016 . Jump up ^ `` Final 2016 - 17 TV Rankings : ' Sunday Night Football ' Winning Streak Continues '' . Deadline Hollywood
. May 26 , 2017 . Retrieved May 26 , 2017 . Jump up ^ Ausiello , Michael ( June 26 , 2017 ) . `` Scandal Farewell Update : Final Season Episode Count Revealed
'' . TVLine . Retrieved July 28 , 2017 . Jump up ^ Gelman , Vlada ( January 8 , 2018 ) . `` Quantico Season 3 and Shondaland 's For the People Get ABC Premiere
Dates '' . TVLine . Retrieved January 8 , 2018 . Jump up ^ Bibel , Sara ( April 6 , 2012 ) . `` Thursday Final Ratings : ' Big Bang Theory ' , ' American Idol '
, ' Person of Interest ' , ' Missing ' , ' Up All Night ' Adjusted Up ; ' Scandal ' Adjusted Down '' . TV by the Numbers .
</item 12>

<item 13>
List of Scandal episodes
Attorney David Rosen ( Joshua Malina ) ; Head of NSA , Jake Ballard ( Scott Foley ) ; chairwoman Elizabeth North ( Portia de Rossi ) ; activist Marcus Walker (
Cornelius Smith Jr . ) ; and head of B613 Eli Pope ( Joe Morton ) . As of January 18 , 2018 , 114 episodes of Scandal have aired , including one special . On
February 10 , 2017 , the show was renewed for a seventh season consisting of 18 episodes . It was later announced it will be the final season . Contents ( hide
) 1 Series overview 2 Episodes 2.1 Season 1 ( 2012 ) 2.2 Season 2 ( 2012 -- 13 ) 2.3 Season 3 ( 2013 -- 14 ) 2.4 Season 4 ( 2014 -- 15 ) 2.5 Season 5 ( 2015 --
16 ) 2.6 Season 6 ( 2017 ) 2.7 Season 7 ( 2017 -- 18 ) 3 Specials 4 Webisodes 4.
</item 13>

<item 14>
List of Scandal episodes
2017 ( 2017 - 04 - 20 ) 611 5.11 102 12 `` Mercy '' Nzingha Stewart Severiano Canales & Ameni Rozsa April 27 , 2017 ( 2017 - 04 - 27 ) 612 5.29 103 13 `` The
Box '' Steph Green Raamla Mohamed & Austin Guzman May 4 , 2017 ( 2017 - 05 - 04 ) 613 5.15 104 14 `` Head Games '' Zetna Fuentes Chris Van Dusen & Juan Carlos
Fernandez May 11 , 2017 ( 2017 - 05 - 11 ) 614 5.10 105 15 `` Tick Tock '' Salli Richardson - Whitfield Zahir McGhee & Michelle Lirtzman May 18 , 2017 ( 2017 -
05 - 18 ) 615 5.23 106 16 `` Transfer of Power '' Tony Goldwyn Matt Byrne & Mark Fish May 18 , 2017 ( 2017 - 05 - 18 ) 616 5.
</item 14>

<item 15>
List of Scandal episodes
2015 ( 2015 - 10 - 01 ) 502 9.12 72 `` Paris is Burning '' Jann Turner Matt Byrne October 8 , 2015 ( 2015 - 10 - 08 ) 503 8.76 73 `` Dog - Whistle Politics ''
Zetna Fuentes Mark Fish October 15 , 2015 ( 2015 - 10 - 15 ) 504 8.06 74 5 `` You Got Served '' Kevin Bray Zahir McGhee October 22 , 2015 ( 2015 - 10 - 22 ) 505
8.28 75 6 `` Get Out of Jail , Free '' Chandra Wilson Chris Van Dusen October 29 , 2015 ( 2015 - 10 - 29 ) 506 7.80 76 7 `` Even the Devil Deserves a Second
Chance '' Oliver Bokelberg Raamla Mohamed November 5 , 2015 ( 2015 - 11 - 05 ) 507 8.03 77 8 `` Rasputin '' John Terlesky Paul William Davies November 12 ,
</item 15>

<item 16>
List of Scandal episodes
2014 ( 2014 - 03 - 13 ) 313 8.22 43 14 `` Kiss Kiss Bang Bang '' Paul McCrane Mark Fish March 20 , 2014 ( 2014 - 03 - 20 ) 314 9.08 44 15 `` Mama Said Knock You
Out '' Tony Goldwyn Zahir McGhee March 27 , 2014 ( 2014 - 03 - 27 ) 315 9.01 45 16 `` The Fluffer '' Jeannot Szwarc Chris Van Dusen & Raamla Mohamed April 3 ,
2014 ( 2014 - 04 - 03 ) 316 9.13 46 17 `` Flesh and Blood '' Debbie Allen Severiano Canales & Miguel Nolla April 10 , 2014 ( 2014 - 04 - 10 ) 317 9.23 47 18 ``
The Price of Free and Fair Elections '' Tom Verica Shonda Rhimes & Mark Wilding April 17 , 2014 ( 2014 - 04 - 17 ) 318 10.
</item 16>

<item 17>
List of Scandal episodes
`` Gladiators Do n't Run '' `` No More Blood '' Season 5 `` Heavy is the Head '' `` Dog - Whistle Politics '' `` Baby , It 's Cold Outside '' Season 6 ``
Transfer of Power '' Season 7 `` Watch Me '' `` Day 101 '' Characters Olivia Pope Abby Whelan Quinn Perkins See also Judy Smith Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_Scandal_episodes&oldid=821580194 '' Categories : Lists of American drama television series episodes Scandal (
TV series ) episodes Hidden categories : Use mdy dates from July 2017 Articles containing potentially dated statements from January 2018 All articles containing
potentially dated statements Episode list using the default LineColor Official website not in Wikidata Talk Contents About Wikipedia Čeština Deutsch Español
Français Nederlands 日本 語 Polski Português Русский 中文 Edit links This page was last edited on 21 January 2018 , at 10 : 18 . About Wikipedia
</item 17>

<item 18>
List of Scandal episodes
Jess Brownell & Nicholas Nardini January 25 , 2018 ( 2018 - 01 - 25 ) 708 TBD 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01
) 710 TBD 117 11 `` Army of One '' TBA TBA February 8 , 2018 ( 2018 - 02 - 08 ) 711 TBD 118 12 TBA TBA TBA March 1 , 2018 ( 2018 - 03 - 01 ) TBA TBD Specials (
edit ) No . Title Narrator Aired between Original air date U.S.
</item 18>

<item 19>
List of Scandal episodes
2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 )
705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something
Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 -
01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 ,
</item 19>

<item 20>
List of Scandal episodes
2017 ( 2017 - 03 - 16 ) 605 5.63 97 7 `` A Traitor Among Us '' Tom Verica Alison Schapker March 23 , 2017 ( 2017 - 03 - 23 ) 607 5.40 98 8 `` A Stomach for
Blood '' Oliver Bokelberg Severiano Canales March 30 , 2017 ( 2017 - 03 - 30 ) 608 6.57 99 9 `` Dead in the Water '' Nicole Rubio Michelle Lirtzman April 6 ,
2017 ( 2017 - 04 - 06 ) 609 5.10 100 10 `` The Decision '' Sharat Raju Johanna Lee April 13 , 2017 ( 2017 - 04 - 13 ) 610 5.35 101 11 `` Trojan Horse '' Jann
Turner Jess Brownell & Nicholas Nardini April 20 , 2017 ( 2017 - 04 - 20 ) 611 5.
</item 20>
=== END ITEM id=cccfafc51e4ce1a9 ===
